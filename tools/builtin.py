"""General-purpose SAFE tools: date/time and a calculator.

Why give an LLM a calculator? Models predict text; they are unreliable at exact
arithmetic, especially large numbers and decimals. A tool returns the exact
answer, and the model only has to phrase it.

The calculator NEVER uses eval(). eval on model-controlled text is arbitrary
code execution (``__import__('os').system(...)``). Instead we parse the
expression into an AST and evaluate only whitelisted node types.
"""

from __future__ import annotations

import ast
import math
import operator
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from security.permissions import Risk
from tools.registry import Tool

# ------------------------------------------------------------- datetime ----


def get_current_datetime(timezone: str | None = None) -> dict:
    if timezone:
        try:
            now = datetime.now(ZoneInfo(timezone))
        except ZoneInfoNotFoundError:
            raise ValueError(f"unknown timezone {timezone!r}; use an IANA name like 'Asia/Kolkata'")
    else:
        now = datetime.now().astimezone()
    return {
        "iso": now.isoformat(timespec="seconds"),
        "date": now.strftime("%A, %d %B %Y"),
        "time": now.strftime("%H:%M:%S"),
        "timezone": timezone or str(now.tzinfo),
    }


# ----------------------------------------------------------- calculator ----

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "abs": abs, "round": round, "floor": math.floor, "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}
_MAX_EXPONENT = 1000      # 9**9**9 would hang the process: cap the work
_MAX_LEN = 200


def _eval(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"exponent too large (max {_MAX_EXPONENT})")
        return _BIN_OPS[type(node.op)](left, right)
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS and not node.keywords):
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculate(expression: str) -> dict:
    expr = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    if len(expr) > _MAX_LEN:
        raise ValueError(f"expression longer than {_MAX_LEN} characters")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"cannot parse expression: {exc.msg}") from exc
    value = _eval(tree)
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    return {"expression": expression, "value": value}


# --------------------------------------------------------------- export ----

def builtin_tools() -> list[Tool]:
    return [
        Tool(
            name="get_current_datetime",
            description=("Get the current date, time and weekday. Use for any question "
                         "about the current time or date, or for date arithmetic "
                         "relative to today."),
            parameters={
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "Optional IANA timezone, e.g. 'Asia/Kolkata', "
                                       "'America/New_York'. Omit for the user's local time.",
                    },
                },
                "required": [],
            },
            func=get_current_datetime,
            risk=Risk.SAFE,
        ),
        Tool(
            name="calculate",
            description=("Evaluate an arithmetic expression exactly. ALWAYS use this for "
                         "any arithmetic instead of computing in your head. Supports "
                         "+ - * / // % ** ( ), sqrt, log, log10, exp, sin, cos, tan, abs, "
                         "round, floor, ceil, pi, e."),
            parameters={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "e.g. '(1250 * 18) / 100' or 'sqrt(2) * pi'",
                    },
                },
                "required": ["expression"],
            },
            func=calculate,
            risk=Risk.SAFE,
        ),
    ]
