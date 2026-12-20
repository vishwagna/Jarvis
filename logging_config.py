"""Logging setup.

Two destinations, on purpose:
  * a rotating FILE log (data/logs/jarvis.log) at the configured level -- the
    full story for debugging;
  * the CONSOLE only at WARNING and above, so log lines never interleave with
    the chat in the terminal.

Privacy rule used across the project: message *contents* are logged only at
DEBUG. INFO lines carry metadata (model, latency, token counts), never what
you said.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from config import LOG_DIR

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(level: str = "INFO") -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()  # idempotent if called twice

    file_handler = RotatingFileHandler(
        LOG_DIR / "jarvis.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(file_handler)

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    root.addHandler(console)

    # The HTTP stack is chatty at DEBUG/INFO; keep it quiet unless it's a problem.
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
