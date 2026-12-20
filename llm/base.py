"""Provider-neutral LLM contract.

Everything above the ``llm`` package (orchestrator, later the tool loop and the
router) talks ONLY to these types. OpenRouter, Groq and Ollama each implement
``LLMClient``; swapping or chaining them (Phase 7 fallback) then needs no change
to the callers.

Why our own error hierarchy instead of letting ``openai.RateLimitError`` leak?
Groq and Ollama raise different exceptions. The router must decide "retry on
another provider?" from ONE vocabulary, so every client translates its native
errors into these.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

Role = Literal["system", "user", "assistant", "tool"]

# How much hidden "thinking" a reasoning model may do before answering.
#   default -> send nothing, the model decides
#   off     -> ask the provider to skip it (models with mandatory reasoning may ignore)
#   minimal/low/medium/high -> reasoning effort
REASONING_LEVELS = ("default", "off", "minimal", "low", "medium", "high")


class _MessageBase(TypedDict):
    role: Role
    content: str | None


class Message(_MessageBase, total=False):
    """One chat message in OpenAI wire format.

    Plain turns use role+content. Tool calling adds two optional keys:
      assistant: content may be None, ``tool_calls`` lists requested calls
      tool:      the result of one call, linked by ``tool_call_id``
    """
    tool_calls: list[dict[str, Any]]
    tool_call_id: str


@dataclass(frozen=True)
class ToolCall:
    """A tool invocation the model asked for. ``arguments`` is the RAW JSON
    string from the model -- untrusted until the registry validates it."""
    id: str
    name: str
    arguments: str


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0      # includes reasoning_tokens
    reasoning_tokens: int = 0       # hidden "thinking" share of completion_tokens

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "Usage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.reasoning_tokens += other.reasoning_tokens


@dataclass
class LLMResponse:
    content: str
    model: str                      # the model that actually answered
    provider: str                   # "openrouter", later "groq" / "ollama"
    usage: Usage = field(default_factory=Usage)
    latency_ms: float = 0.0
    finish_reason: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)

    def assistant_message(self) -> Message:
        """This response as an assistant message to append to the conversation
        (required before the tool results that answer its calls)."""
        msg: Message = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            msg["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": c.arguments}}
                for c in self.tool_calls
            ]
        return msg


# ---------------------------------------------------------------- errors ----
class LLMError(Exception):
    """Base class for every provider failure.

    ``retryable`` tells the caller whether trying again (or trying another
    provider) can possibly help.
    """

    retryable: bool = False

    def __init__(self, message: str, *, provider: str = "", status: int | None = None):
        super().__init__(message)
        self.provider = provider
        self.status = status


class LLMAuthError(LLMError):
    """Bad / missing / revoked API key. Retrying will not help."""


class LLMRateLimitError(LLMError):
    """429 or free-tier quota exhausted."""
    retryable = True


class LLMConnectionError(LLMError):
    """Network down, DNS, timeout."""
    retryable = True


class LLMServerError(LLMError):
    """5xx from the provider or the upstream model host."""
    retryable = True


class LLMRequestError(LLMError):
    """4xx caused by our request: unknown model, context too long, bad params."""


class LLMBadResponseError(LLMError):
    """HTTP 200 but no usable content (empty choices, null message)."""
    retryable = True


# ---------------------------------------------------------- interface ----
class LLMClient(ABC):
    """Minimal synchronous chat interface every provider implements."""

    provider_name: str = "unknown"

    @property
    @abstractmethod
    def model(self) -> str:
        ...

    @abstractmethod
    def set_model(self, model: str) -> None:
        ...

    # Reasoning control is optional: providers that support it override these.
    @property
    def reasoning(self) -> str:
        return "default"

    def set_reasoning(self, level: str) -> None:
        raise ValueError(f"{self.provider_name} does not support reasoning control")

    @abstractmethod
    def chat(
        self,
        messages: list[Message],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        reasoning: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
    ) -> LLMResponse:
        """Send the full message list, return one completion or raise LLMError.

        ``tools`` are OpenAI-format function schemas; when the model decides to
        use them, ``LLMResponse.tool_calls`` is non-empty (content may be "").
        ``tool_choice``: "auto" (default when tools given) or "none".

        ``reasoning`` overrides the client's level for this call only (e.g. a
        background task that needs little thinking). Providers without
        reasoning control ignore it.
        """
