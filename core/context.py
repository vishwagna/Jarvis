"""Conversation context (short-term memory for one session).

Responsibilities:
  * hold the system prompt and the user/assistant turns;
  * produce the exact message list sent to the LLM;
  * keep that list inside a budget so long chats don't overflow the model's
    context window (or burn free-tier tokens).

Trimming policy:
  * the system prompt is never dropped;
  * whole TURNS (user + assistant pair) are dropped oldest-first, so the
    history always starts with a user message and never with an orphaned reply;
  * two limits, message count and characters. Characters are a cheap proxy for
    tokens (~4 chars/token for English). Exact token counting needs a
    tokenizer per model -- not worth the dependency in Phase 1.

Long-term memory (Phase 2, SQLite) injects relevant facts per request via
``build_messages(memory_block=...)``; this class stays the "working memory"
for the live conversation.
"""

from __future__ import annotations

import logging

from llm.base import Message

log = logging.getLogger(__name__)


class ConversationContext:
    def __init__(self, system_prompt: str, *, max_messages: int = 20, max_chars: int = 24000):
        if max_messages < 2:
            raise ValueError("max_messages must allow at least one user/assistant pair")
        self._system: Message = {"role": "system", "content": system_prompt}
        self._turns: list[Message] = []
        self.max_messages = max_messages
        self.max_chars = max_chars

    # ----------------------------------------------------------- read ----
    @property
    def turns(self) -> list[Message]:
        return list(self._turns)

    def __len__(self) -> int:
        return len(self._turns)

    def build_messages(self, pending_user: str | None = None,
                       memory_block: str | None = None) -> list[Message]:
        """Messages to send: system (+ recalled memory) + history (+ new user turn).

        The memory block is merged into the system message for THIS request
        only and never stored in history -- otherwise every turn would carry
        a stale copy of it. One system message (not two) because some models
        ignore or reject a second one.
        """
        system = self._system
        if memory_block:
            system = {"role": "system",
                      "content": f"{self._system['content']}\n\n{memory_block}"}
        msgs: list[Message] = [system, *self._turns]
        if pending_user is not None:
            msgs.append({"role": "user", "content": pending_user})
        return msgs

    # ---------------------------------------------------------- write ----
    def commit_turn(self, user_text: str, assistant_text: str) -> None:
        """Record a COMPLETED exchange, then enforce the budget.

        Committing only after a successful reply means a failed LLM call leaves
        no dangling user message behind (which would make the next request send
        two user messages in a row).
        """
        self._turns.append({"role": "user", "content": user_text})
        self._turns.append({"role": "assistant", "content": assistant_text})
        self._trim()

    def reset(self) -> None:
        self._turns.clear()

    def set_system_prompt(self, prompt: str) -> None:
        self._system = {"role": "system", "content": prompt}

    # -------------------------------------------------------- budget ----
    def _chars(self) -> int:
        return len(self._system["content"]) + sum(len(m["content"]) for m in self._turns)

    def _trim(self) -> None:
        dropped = 0
        # Keep at least the latest pair even if it alone exceeds the char budget.
        while len(self._turns) > 2 and (
            len(self._turns) > self.max_messages or self._chars() > self.max_chars
        ):
            del self._turns[:2]
            dropped += 1
        if dropped:
            log.info("Trimmed %d old turn(s); %d messages kept", dropped, len(self._turns))
