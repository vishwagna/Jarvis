"""Tool registry: the single list of things JARVIS can DO.

Each tool = name + description + JSON-schema parameters + risk + Python
function. The registry:
  1. exports schemas in OpenAI function-calling format (what the LLM sees);
  2. turns a model's ToolCall into a validated, permission-checked execution;
  3. always returns a JSON-serialisable result -- errors included -- so the
     model can read what happened and recover, and the app never crashes
     because a model produced bad arguments.

Why hand-rolled validation instead of the ``jsonschema`` package? Our schemas
are flat (top-level scalar params). A ~40-line checker covers that without a
dependency; swap in jsonschema if tools ever need nested objects.

Writing good tool DESCRIPTIONS matters as much as the code: they are the only
thing the model reads when deciding which tool to call and how.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from llm.base import ToolCall
from security.permissions import PermissionPolicy, Risk

log = logging.getLogger(__name__)

MAX_RESULT_CHARS = 4000   # keeps one chatty tool from flooding the context

_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]          # JSON schema: {"type": "object", "properties": ..., "required": [...]}
    func: Callable[..., Any]
    risk: Risk = Risk.SAFE
    approval_note: str = ""             # shown to the human in the approval prompt
    side_effects: bool = False          # changes something (opens, saves, deletes)
    untrusted_output: bool = False      # returns text written by someone else

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolArgumentError(ValueError):
    pass


class ToolRegistry:
    def __init__(self, policy: PermissionPolicy) -> None:
        self.policy = policy
        self._tools: dict[str, Tool] = {}
        self._untrusted_seen = False

    def begin_turn(self) -> None:
        """Called once per user message, before any tool runs."""
        self._untrusted_seen = False

    # ------------------------------------------------------------ register ----
    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name {tool.name!r}")
        if tool.parameters.get("type") != "object":
            raise ValueError(f"{tool.name}: parameters must be a JSON object schema")
        self._tools[tool.name] = tool

    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        return [t.schema() for t in self._tools.values()
                if t.name not in self.policy.disabled]

    # ------------------------------------------------------------- execute ----
    def execute(self, call: ToolCall) -> dict[str, Any]:
        """Run one model-requested call. Never raises; returns a result dict."""
        tool = self._tools.get(call.name)
        if tool is None:
            return {"ok": False, "error": f"Unknown tool {call.name!r}. "
                    f"Available: {', '.join(self._tools)}"}
        try:
            args = self._parse_args(tool, call.arguments)
        except ToolArgumentError as exc:
            log.info("Bad arguments for %s: %s", tool.name, exc)
            return {"ok": False, "error": f"Invalid arguments: {exc}"}

        # Prompt-injection guard: once file or script text has entered this
        # turn, it may be steering the model, so anything with side effects
        # needs a human yes even if it is normally SAFE.
        risk, note = tool.risk, tool.approval_note
        if self._untrusted_seen and tool.side_effects and risk is Risk.SAFE:
            risk = Risk.CONFIRM
            note = "Asking because JARVIS has just read outside text, which could be steering it."
        decision = self.policy.check(tool.name, risk, args, note)
        if not decision.allowed:
            return {"ok": False, "error": f"Permission denied: {decision.reason}. "
                    "Do not retry; tell the user."}

        if tool.untrusted_output:
            self._untrusted_seen = True     # before running: errors carry outside text too
        started = time.perf_counter()
        try:
            result = tool.func(**args)
        except ValueError as exc:  # expected refusal / bad input: no traceback
            log.info("Tool %s refused: %s", tool.name, exc)
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # a tool bug must not kill the conversation
            log.exception("Tool %s failed", tool.name)
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        log.info("Tool %s ok in %.0fms", tool.name, (time.perf_counter() - started) * 1000)
        if not tool.untrusted_output:       # keep file contents out of the log
            log.debug("Tool %s args=%s result=%s", tool.name, args, result)
        return {"ok": True, "result": result}

    @staticmethod
    def to_message_content(result: dict[str, Any]) -> str:
        text = json.dumps(result, ensure_ascii=False, default=str)
        if len(text) > MAX_RESULT_CHARS:
            text = text[:MAX_RESULT_CHARS] + " ...[truncated]"
        return text

    # ---------------------------------------------------------- validation ----
    @staticmethod
    def _parse_args(tool: Tool, raw: str) -> dict[str, Any]:
        try:
            args = json.loads(raw or "{}")
        except json.JSONDecodeError as exc:
            raise ToolArgumentError(f"arguments are not valid JSON ({exc.msg})") from exc
        if not isinstance(args, dict):
            raise ToolArgumentError("arguments must be a JSON object")

        props: dict[str, Any] = tool.parameters.get("properties", {})
        for name in tool.parameters.get("required", []):
            if name not in args:
                raise ToolArgumentError(f"missing required argument {name!r}")

        clean: dict[str, Any] = {}
        for name, value in args.items():
            spec = props.get(name)
            if spec is None:
                log.info("Ignoring unexpected argument %r for %s", name, tool.name)
                continue
            expected = _TYPES.get(spec.get("type", "string"), (object,))
            # bool is a subclass of int in Python; don't let True pass as 1.
            if isinstance(value, bool) and bool not in expected:
                raise ToolArgumentError(f"{name!r} must be {spec.get('type')}")
            if spec.get("type") == "integer" and isinstance(value, float) and value.is_integer():
                value = int(value)
            if not isinstance(value, expected):
                raise ToolArgumentError(f"{name!r} must be {spec.get('type')}, "
                                        f"got {type(value).__name__}")
            if "enum" in spec and value not in spec["enum"]:
                raise ToolArgumentError(f"{name!r} must be one of {spec['enum']}")
            clean[name] = value
        return clean
