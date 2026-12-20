"""Run predefined Python scripts from jarvis/scripts/.

The model picks a NAME from a fixed list. It cannot pass arguments, supply
code or create scripts (no tool writes files). Only put scripts there that you
have read: once approved, they run with your user account's access.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

from security.permissions import Risk
from tools.registry import Tool

TIMEOUT_SECONDS = 60
MAX_OUTPUT_CHARS = 3000


def _summary(path: Path) -> str:
    """First docstring line, read without executing the script."""
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8")))
    except (OSError, SyntaxError, ValueError):
        return ""
    return (doc or "").strip().split("\n", 1)[0]


def script_tools(scripts_dir: Path) -> list[Tool]:
    scripts = {p.stem: p for p in sorted(scripts_dir.glob("*.py"))
               if p.is_file() and not p.is_symlink()}
    if not scripts:
        return []

    def run_script(name: str) -> dict:
        path = scripts.get(name)
        if path is None:
            raise ValueError(f"unknown script {name!r}")
        # Minimal environment: the script must not inherit OPENROUTER_API_KEY.
        env = {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "TMPDIR") if k in os.environ}
        try:
            done = subprocess.run(
                [sys.executable, "-I", str(path)], capture_output=True, text=True,
                timeout=TIMEOUT_SECONDS, cwd=scripts_dir, env=env, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise ValueError(f"script stopped after {TIMEOUT_SECONDS}s") from exc
        if done.returncode != 0:
            raise ValueError(f"script failed (exit {done.returncode}): {done.stderr[-500:]}")
        return {"script": name, "output": done.stdout[:MAX_OUTPUT_CHARS],
                "truncated": len(done.stdout) > MAX_OUTPUT_CHARS}

    listing = "; ".join(f"{n}: {_summary(p) or 'no description'}" for n, p in scripts.items())
    return [Tool(
        name="run_script",
        description=f"Run one of the user's predefined scripts. Available -- {listing}",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string", "enum": list(scripts)}},
            "required": ["name"],
        },
        func=run_script,
        risk=Risk.CONFIRM,
        approval_note="Runs with your account's access; its output goes to the cloud model.",
        side_effects=True,
        untrusted_output=True,
    )]
