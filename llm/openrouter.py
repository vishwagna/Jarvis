"""OpenRouter client.

OpenRouter speaks the OpenAI Chat Completions protocol, so we reuse the
official ``openai`` SDK and just point ``base_url`` at OpenRouter.

Typed requests: the SDK retries connection errors, 408/409/429 and 5xx with
exponential backoff and honours ``Retry-After``. We configure that rather than
writing a second retry loop on top (two nested loops multiply wait times and
hide what happened). Our job here is to TRANSLATE outcomes into the neutral
``LLMError`` family and to validate the response body, because free models on
OpenRouter occasionally return 200 with no choices or empty content.
"""

from __future__ import annotations

import logging
import signal
import threading
import time
from contextlib import contextmanager

import openai
from openai import OpenAI

from llm.base import (
    LLMAuthError,
    LLMBadResponseError,
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMRequestError,
    LLMResponse,
    LLMServerError,
    Message,
    REASONING_LEVELS,
    ToolCall,
    Usage,
)

log = logging.getLogger(__name__)


@contextmanager
def _deadline(seconds: float):
    """Bound even a trickling HTTP body in the macOS CLI, without orphan requests."""
    if (not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread()
            or signal.getitimer(signal.ITIMER_REAL)[0]):
        yield  # SDK socket timeout still applies outside the standalone CLI.
        return

    def expired(signum, frame):
        raise LLMConnectionError("Model response timed out")

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class OpenRouterClient(LLMClient):
    provider_name = "openrouter"

    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = "https://openrouter.ai/api/v1",
        temperature: float = 0.6,
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        max_retries: int = 3,
        voice_timeout_seconds: float | None = None,
        voice_max_retries: int | None = None,
        app_title: str = "JARVIS",
        reasoning: str = "default",
    ) -> None:
        self._voice = False
        self._voice_timeout = timeout_seconds if voice_timeout_seconds is None else voice_timeout_seconds
        self._voice_retries = max_retries if voice_max_retries is None else voice_max_retries
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._reasoning = reasoning
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=max_retries,
            # Optional OpenRouter attribution header (shows on your dashboard).
            default_headers={"X-Title": app_title},
        )

    # ------------------------------------------------------------ model ----
    @property
    def model(self) -> str:
        return self._model

    def set_model(self, model: str) -> None:
        model = model.strip()
        if not model:
            raise ValueError("model id must be non-empty")
        log.info("Model switched %s -> %s", self._model, model)
        self._model = model

    @property
    def reasoning(self) -> str:
        return self._reasoning

    def set_reasoning(self, level: str) -> None:
        level = level.strip().lower()
        if level not in REASONING_LEVELS:
            raise ValueError(f"reasoning must be one of {', '.join(REASONING_LEVELS)}")
        log.info("Reasoning switched %s -> %s", self._reasoning, level)
        self._reasoning = level

    @staticmethod
    def _reasoning_body(level: str) -> dict:
        """OpenRouter's unified ``reasoning`` request field.

        exclude=True: don't send the thinking text back to us (we never show it).
        It is still generated and still counts against limits -- only effort/off
        actually reduces it.
        """
        if level == "default":
            return {}
        if level == "off":
            return {"reasoning": {"enabled": False}}
        return {"reasoning": {"effort": level, "exclude": True}}

    # ------------------------------------------------------------- chat ----
    @contextmanager
    def voice_turn(self):
        self._voice = True
        try:
            yield
        finally:
            self._voice = False

    def _complete(self, **kwargs) -> LLMResponse:
        started = time.perf_counter()

        def request(client):
            completion = client.chat.completions.create(**kwargs)
            return self._parse(completion, (time.perf_counter() - started) * 1000)

        if not self._voice:
            return request(self._client)
        # Retry only this HTTP request, never the surrounding tool loop.
        client = self._client.with_options(timeout=self._voice_timeout, max_retries=0)
        for attempt in range(self._voice_retries + 1):
            try:
                with _deadline(self._voice_timeout):
                    return request(client)
            except (openai.APIConnectionError, openai.InternalServerError,
                    LLMConnectionError, LLMBadResponseError):
                if attempt == self._voice_retries:
                    raise
                print(f"[voice] Model unavailable or slow. Retry {attempt + 1}/{self._voice_retries}...",
                      flush=True)
                time.sleep(0.5)

    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning: str | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        level = self._reasoning if reasoning is None else reasoning
        log.debug("Request to %s with %d messages, %d tools",
                  self._model, len(messages), len(tools or []))
        kwargs = {}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        try:
            response = self._complete(
                model=self._model,
                messages=messages,
                temperature=self._temperature if temperature is None else temperature,
                max_tokens=self._max_tokens if max_tokens is None else max_tokens,
                # Non-standard OpenAI fields go through extra_body.
                extra_body=self._reasoning_body(level) or None,
                **kwargs,
            )
        except openai.APIError as exc:
            raise self._translate(exc) from exc

        log.info(
            "LLM ok provider=%s model=%s latency=%.0fms tokens=%d/%d "
            "(reasoning %d) effort=%s finish=%s tool_calls=%s",
            self.provider_name, response.model, response.latency_ms,
            response.usage.prompt_tokens, response.usage.completion_tokens,
            response.usage.reasoning_tokens, level, response.finish_reason,
            [c.name for c in response.tool_calls] or "-",
        )
        return response

    # ---------------------------------------------------------- helpers ----
    def _parse(self, completion, latency_ms: float) -> LLMResponse:
        choices = getattr(completion, "choices", None) or []
        if not choices:
            # OpenRouter can put an upstream error in the body with HTTP 200.
            detail = getattr(completion, "error", None)
            raise LLMBadResponseError(
                f"No choices in response ({detail})" if detail else "No choices in response",
                provider=self.provider_name,
            )

        choice = choices[0]
        message = choice.message
        content = (message.content or "").strip() if message else ""
        tool_calls = [
            ToolCall(id=tc.id, name=tc.function.name, arguments=tc.function.arguments or "{}")
            for tc in (getattr(message, "tool_calls", None) or [])
            if getattr(tc, "function", None) is not None
        ]
        # Empty text is normal when the model is calling tools instead.
        if not content and not tool_calls:
            hint = (" -- the model likely spent max_tokens thinking; raise "
                    "LLM_MAX_TOKENS or lower LLM_REASONING"
                    if choice.finish_reason == "length" else "")
            raise LLMBadResponseError(
                f"Empty content (finish_reason={choice.finish_reason}){hint}",
                provider=self.provider_name,
            )

        usage = Usage()
        if completion.usage:
            details = getattr(completion.usage, "completion_tokens_details", None)
            usage = Usage(
                prompt_tokens=completion.usage.prompt_tokens or 0,
                completion_tokens=completion.usage.completion_tokens or 0,
                reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0) if details else 0,
            )

        return LLMResponse(
            content=content,
            model=completion.model or self._model,
            provider=self.provider_name,
            usage=usage,
            latency_ms=latency_ms,
            finish_reason=choice.finish_reason,
            tool_calls=tool_calls,
        )

    def _translate(self, exc: openai.APIError) -> LLMError:
        """Map SDK exceptions onto our provider-neutral hierarchy."""
        p = self.provider_name
        status = getattr(exc, "status_code", None)
        detail = getattr(exc, "message", None) or str(exc)

        if isinstance(exc, (openai.APITimeoutError, openai.APIConnectionError)):
            err: LLMError = LLMConnectionError(f"Cannot reach OpenRouter: {detail}", provider=p)
        elif isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
            err = LLMAuthError(f"Authentication failed: {detail}", provider=p, status=status)
        elif isinstance(exc, openai.RateLimitError):
            err = LLMRateLimitError(f"Rate limited: {detail}", provider=p, status=status)
        elif status == 402:
            # OpenRouter: insufficient credits (can happen on paid ids by mistake).
            err = LLMAuthError(f"Payment required: {detail}", provider=p, status=status)
        elif status is not None and status >= 500:
            err = LLMServerError(f"Provider error {status}: {detail}", provider=p, status=status)
        elif status is not None:
            err = LLMRequestError(f"Request rejected {status}: {detail}", provider=p, status=status)
        else:
            err = LLMError(f"Unexpected API error: {detail}", provider=p)

        log.warning("LLM failure %s status=%s: %s", type(err).__name__, status, detail)
        return err
