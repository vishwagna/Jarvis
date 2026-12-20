"""Permission policy: decides whether a tool call may run.

Principles:
  * ALLOWLIST, not blocklist. Only tools registered in code exist; the model
    cannot name anything else into existence. There is no "run shell" tool.
  * Every tool declares a RISK level:
        SAFE     read-only or trivially reversible -> runs automatically
        CONFIRM  changes or deletes something     -> a human must approve
  * FAIL CLOSED. If a CONFIRM tool is requested and there is no approver
    (e.g. a future voice-only or background mode), the answer is NO.
  * The LLM never decides permissions. It only *requests*; this module and
    the human decide. Prompt instructions are not a security boundary.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Callable

log = logging.getLogger(__name__)


class Risk(str, Enum):
    SAFE = "safe"
    CONFIRM = "confirm"


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


# (tool_name, validated_args, note for the human) -> True to allow
Approver = Callable[[str, dict, str], bool]


class PermissionPolicy:
    def __init__(self, approver: Approver | None = None,
                 disabled: set[str] | None = None) -> None:
        self.approver = approver
        self.disabled = disabled or set()

    def check(self, name: str, risk: Risk, args: dict, note: str = "") -> Decision:
        if name in self.disabled:
            return self._log(name, Decision(False, "this tool is disabled in configuration"))
        if risk is Risk.SAFE:
            return self._log(name, Decision(True, "safe tool"))
        if self.approver is None:
            return self._log(name, Decision(False, "needs approval and no approver is available"))
        try:
            approved = bool(self.approver(name, args, note))
        except (EOFError, KeyboardInterrupt):
            approved = False
        return self._log(name, Decision(approved, "approved by user" if approved
                                        else "denied by user"))

    @staticmethod
    def _log(name: str, decision: Decision) -> Decision:
        log.info("Permission %s for %s: %s",
                 "GRANTED" if decision.allowed else "DENIED", name, decision.reason)
        return decision
