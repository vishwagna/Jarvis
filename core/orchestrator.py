"""JARVIS orchestrator: the single entry point for "user said X, what now?".

Pipeline per message (Phase 3):

    recall facts (memory) -> build messages (context)
      -> TOOL LOOP:
           LLM(messages, tool schemas)
             text reply?   -> done
             tool calls?   -> for each: validate -> permission -> execute
                              append results, ask the LLM again
      -> commit (user, final reply) to context -> persist to memory

Design decisions:
  * Exact app commands can run locally through the same permission gate.
    Other requests use model-selected tools.
  * Bounded loop (``max_tool_steps``). After the limit, one last call with
    tool_choice="none" forces a plain-text answer instead of looping forever.
  * Only the user message and the FINAL reply enter conversation history.
    Intermediate tool traffic stays in the per-request working list: keeps
    the context small, at the cost of the model not seeing raw tool output
    in later turns (its final reply usually restates what matters).
  * If a model rejects tool schemas (not every free model supports tools),
    retry once without tools and remember that for this model.

Lifecycle:
    start()  open a memory session; extract facts left pending by a crashed run
    close()  extract facts from this session; close the session
Memory is optional and fail-soft: a DB problem is logged and chat continues.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from typing import Callable

from core.context import ConversationContext
from llm.base import (
    LLMAuthError,
    LLMClient,
    LLMConnectionError,
    LLMError,
    LLMRateLimitError,
    LLMRequestError,
    LLMResponse,
    Message,
    ToolCall,
    Usage,
)
from memory.extractor import FactExtractor
from memory.manager import MemoryManager
from tools.registry import ToolRegistry

log = logging.getLogger(__name__)

# (tool call, result dict) -> None. Lets a UI show tool activity.
ToolObserver = Callable[[ToolCall, dict], None]


@dataclass
class SessionStats:
    requests: int = 0
    failures: int = 0
    tool_calls: int = 0
    usage: Usage = field(default_factory=Usage)


@dataclass
class Reply:
    text: str
    ok: bool                 # False -> text is a user-facing error message
    model: str | None = None
    tools_used: list[str] = field(default_factory=list)


class Orchestrator:
    def __init__(self, llm: LLMClient, context: ConversationContext,
                 memory: MemoryManager | None = None,
                 extractor: FactExtractor | None = None,
                 tools: ToolRegistry | None = None,
                 *, max_tool_steps: int = 5,
                 on_tool_call: ToolObserver | None = None) -> None:
        self.llm = llm
        self.context = context
        self.memory = memory
        self.extractor = extractor
        self.tools = tools
        self.max_tool_steps = max_tool_steps
        self.on_tool_call = on_tool_call
        self.stats = SessionStats()
        self._no_tool_models: set[str] = set()

    # ----------------------------------------------------------- lifecycle ----
    def start(self) -> int:
        """Open a memory session. Returns facts recovered from earlier runs."""
        if not self.memory:
            return 0
        try:
            self.memory.start_session(self.llm.model)
        except sqlite3.Error:
            log.exception("Memory unavailable; continuing without it")
            self.memory = self.extractor = None
            return 0
        return self._extract()

    def close(self) -> int:
        """Extract this session's facts and close it. Returns facts saved."""
        if not self.memory:
            return 0
        saved = self._extract()
        try:
            self.memory.end_session()
        except sqlite3.Error:
            log.exception("Could not close memory session")
        return saved

    def _extract(self) -> int:
        if not self.extractor:
            return 0
        try:
            saved, usage = self.extractor.run_pending()
        except sqlite3.Error:
            log.exception("Fact extraction failed")
            return 0
        self.stats.usage.add(usage)
        return saved

    # -------------------------------------------------------------- respond ----
    def respond(self, user_text: str) -> Reply:
        user_text = user_text.strip()
        if not user_text:
            return Reply(text="", ok=True)

        memory_block = None
        if self.memory:
            try:
                memory_block = self.memory.build_memory_block(user_text)
            except sqlite3.Error:
                log.exception("Memory recall failed; answering without it")

        messages = self.context.build_messages(pending_user=user_text,
                                               memory_block=memory_block)
        log.debug("User: %s", user_text)

        try:
            local = self._local_app(user_text)
            if local is not None:
                result, tools_used = local
            else:
                result, tools_used = self._run_tool_loop(messages)
        except LLMError as exc:
            self.stats.failures += 1
            # Not committed -> history stays consistent. Note: tools that already
            # ran in this turn (e.g. a saved fact) are NOT rolled back.
            return Reply(text=self._friendly_error(exc), ok=False)

        self.context.commit_turn(user_text, result.content)
        log.debug("Assistant: %s", result.content)

        if self.memory:
            try:
                self.memory.log_message("user", user_text)
                self.memory.log_message("assistant", result.content)
            except sqlite3.Error:
                log.exception("Could not persist messages")

        return Reply(text=result.content, ok=True, model=result.model,
                     tools_used=tools_used)

    # ------------------------------------------------------------ tool loop ----
    def _local_app(self, text: str) -> tuple[LLMResponse, list[str]] | None:
        """Exact app requests still use registry validation and permission checks."""
        if not self.tools:
            return None
        command = text.casefold().rstrip(".!?")
        verb, _, target = command.partition(" ")
        action = {"close": "close_app", "quit": "close_app",
                  "open": "open_app", "launch": "open_app"}.get(verb)
        if not action:
            return None
        target = target.removeprefix("the ").removesuffix(" app")
        for tool in self.tools.tools():
            if tool.name != action:
                continue
            for name in tool.parameters["properties"]["name"]["enum"]:
                if name.casefold() != target:
                    continue
                self.tools.begin_turn()
                call = ToolCall("local-app", action, json.dumps({"name": name}))
                output = self.tools.execute(call)
                self.stats.tool_calls += 1
                if self.on_tool_call:
                    self.on_tool_call(call, output)
                if action == "close_app":
                    return self._quit_reply([output]), [action]
                message = f"Opened {name}." if output["ok"] else f"I couldn't open {name}."
                return LLMResponse(message, "local", "local"), [action]
        return None

    @staticmethod
    def _quit_reply(outputs: list[dict]) -> LLMResponse:
        """Never let model wording turn a missing app or pending quit into success."""
        messages = []
        for output in outputs:
            if not output["ok"]:
                if output["error"].startswith("Permission denied"):
                    messages.append("I didn't quit the app. Permission wasn't granted.")
                else:
                    messages.append("I couldn't verify whether the app quit.")
                continue
            result = output["result"]
            name = result["app"]
            messages.append({
                "absent": f"I couldn't find {name} running. I didn't send a quit request.",
                "requested": f"{name} is still running after my quit request. Check for a save prompt.",
                "closed": f"{name} has closed.",
            }.get(result["status"], f"I couldn't verify whether {name} quit."))
        return LLMResponse(content=" ".join(messages), model="local", provider="local")

    def _tool_schemas(self) -> list[dict] | None:
        if not self.tools or self.llm.model in self._no_tool_models:
            return None
        return self.tools.schemas() or None

    def _chat(self, messages: list[Message], **kwargs) -> LLMResponse:
        result = self.llm.chat(messages, **kwargs)
        self.stats.requests += 1
        self.stats.usage.add(result.usage)
        return result

    def _run_tool_loop(self, messages: list[Message]) -> tuple[LLMResponse, list[str]]:
        working = list(messages)      # per-request scratchpad; context untouched
        tools_used: list[str] = []
        if self.tools:
            self.tools.begin_turn()

        for step in range(1, self.max_tool_steps + 1):
            schemas = self._tool_schemas()
            try:
                result = self._chat(working, tools=schemas)
            except LLMRequestError as exc:
                if not schemas or "tool" not in str(exc).lower():
                    raise
                # Most likely "this model/provider does not support tools".
                log.warning("Model %s rejected tool schemas (%s); continuing without tools",
                            self.llm.model, exc)
                self._no_tool_models.add(self.llm.model)
                result = self._chat(working)

            if not result.tool_calls:
                if not result.content:
                    raise LLMError("Model returned neither text nor tool calls")
                return result, tools_used

            log.info("Step %d: model requested %s", step, [c.name for c in result.tool_calls])
            working.append(result.assistant_message())
            quit_outputs = []
            for call in result.tool_calls:
                output = self.tools.execute(call)
                self.stats.tool_calls += 1
                tools_used.append(call.name)
                if call.name == "close_app":
                    quit_outputs.append(output)
                if self.on_tool_call:
                    self.on_tool_call(call, output)
                working.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": ToolRegistry.to_message_content(output),
                })

            if quit_outputs:
                return self._quit_reply(quit_outputs), tools_used

        # Step budget exhausted: force a text answer from what was gathered.
        log.warning("Tool step limit (%d) reached; forcing a final answer", self.max_tool_steps)
        result = self._chat(working, tools=self._tool_schemas(), tool_choice="none")
        if not result.content:
            raise LLMError("Model did not produce an answer within the tool step limit")
        return result, tools_used

    # --------------------------------------------------------------- misc ----
    def reset(self) -> None:
        """Clear the live conversation. Long-term memory is untouched."""
        self.context.reset()
        log.info("Conversation reset")

    @staticmethod
    def _friendly_error(exc: LLMError) -> str:
        """Translate failures into something actionable for the user.

        Full technical detail is already in the log file.
        """
        if isinstance(exc, LLMAuthError):
            return "I can't authenticate with the model provider. Check OPENROUTER_API_KEY in .env."
        if isinstance(exc, LLMRateLimitError):
            if "free-models-per-day" in str(exc).lower():
                return ("The free-model daily request limit is exhausted. Wait for it to reset, "
                        "or switch to another available model with /model <id>.")
            return ("The free model is rate-limited right now. Wait a minute, "
                    "or switch models with /model <id>.")
        if isinstance(exc, LLMConnectionError):
            return "The model didn't respond in time or couldn't be reached. Check any actions before trying again."
        if isinstance(exc, LLMRequestError):
            return f"The provider rejected the request ({exc}). Is the model id correct?"
        return f"Something went wrong talking to the model: {exc}"
