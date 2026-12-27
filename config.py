"""Central configuration.

Every tunable value is read from the environment (.env) ONCE, validated, and
frozen into a ``Settings`` object. The rest of the code receives that object
instead of calling ``os.getenv`` itself, which gives us:

  * one place to see every knob the app has,
  * fail-fast startup with a readable message instead of a crash mid-chat,
  * easy testing (build a Settings by hand, no env juggling).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from llm.base import REASONING_LEVELS

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
LOG_DIR = DATA_DIR / "logs"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

DEFAULT_APPS = "Safari,Notes,Calendar,Reminders,Calculator,Music,Finder,Visual Studio Code"
DEFAULT_DIRS = "~/Documents,~/Desktop,~/Downloads,"



class ConfigError(Exception):
    """Raised when configuration is missing or invalid."""


def _get_str(name: str, default: str | None = None, *, required: bool = False) -> str:
    value = os.getenv(name, default)
    if value is not None:
        value = value.strip()
    if required and not value:
        raise ConfigError(
            f"{name} is not set. Copy .env.example to .env and fill it in."
        )
    return value or ""


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    raw = raw.strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigError(f"{name}={raw!r} must be true or false")


def _get_number(name: str, default: str, cast, *, minimum=None, maximum=None):
    raw = os.getenv(name, default).strip()
    try:
        value = cast(raw)
    except ValueError as exc:
        raise ConfigError(f"{name}={raw!r} is not a valid {cast.__name__}") from exc
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name}={value} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name}={value} must be <= {maximum}")
    return value


def _get_list(name: str, default: str) -> tuple[str, ...]:
    """Comma-separated. Unset uses the default; set but empty means none."""
    raw = os.getenv(name, default)
    return tuple(dict.fromkeys(x.strip() for x in raw.split(",") if x.strip()))


def _resolve_path(raw: str) -> Path:
    """Relative paths are relative to the project folder, not the shell's cwd."""
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass(frozen=True)
class VoiceSettings:
    name: str = "Daniel"
    rate: int = 175
    language: str = "en"
    interrupt: bool = True


def load_voice_settings() -> VoiceSettings:
    """Read after load_settings has loaded the project's .env."""
    return VoiceSettings(
        name=_get_str("VOICE_NAME", "Daniel"),
        rate=_get_number("VOICE_RATE", "175", int, minimum=90, maximum=350),
        language=_get_str("VOICE_LANGUAGE", "en").lower(),
        interrupt=_get_bool("VOICE_INTERRUPT", True),
    )


@dataclass(frozen=True)
class Settings:
    # Provider
    openrouter_api_key: str
    openrouter_model: str
    openrouter_base_url: str

    # Generation
    temperature: float
    max_tokens: int
    timeout_seconds: float
    max_retries: int
    voice_timeout_seconds: float
    voice_max_retries: int
    reasoning: str          # default | off | minimal | low | medium | high

    # Conversation window
    max_history_messages: int
    max_history_chars: int

    # Long-term memory (Phase 2)
    memory_enabled: bool
    memory_db_path: Path
    memory_max_facts: int

    # Tool calling (Phase 3)
    tools_enabled: bool
    tool_max_steps: int
    tools_disabled: frozenset[str]

    # macOS automation (Phase 4)
    macos_enabled: bool
    allowed_apps: tuple[str, ...]
    allowed_dirs: tuple[Path, ...]

    # Persona
    assistant_name: str
    user_name: str

    # Logging
    log_level: str

    def __repr__(self) -> str:  # never leak the key into logs/tracebacks
        masked = self.openrouter_api_key[:8] + "..." if self.openrouter_api_key else ""
        return (
            f"Settings(model={self.openrouter_model!r}, key={masked!r}, "
            f"temperature={self.temperature}, max_tokens={self.max_tokens}, "
            f"reasoning={self.reasoning!r}, memory={self.memory_enabled}, "
            f"tools={self.tools_enabled})"
        )


def load_settings(env_file: Path | None = None) -> Settings:
    """Load .env (if present) and build a validated Settings object."""
    load_dotenv(env_file or PROJECT_ROOT / ".env")

    log_level = _get_str("LOG_LEVEL", "INFO").upper()
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR"}:
        raise ConfigError(f"LOG_LEVEL={log_level!r} is not a valid level")

    reasoning = _get_str("LLM_REASONING", "default").lower() or "default"
    if reasoning not in REASONING_LEVELS:
        raise ConfigError(
            f"LLM_REASONING={reasoning!r} must be one of {', '.join(REASONING_LEVELS)}"
        )

    timeout = _get_number("LLM_TIMEOUT_SECONDS", "60", float, minimum=1)
    retries = _get_number("LLM_MAX_RETRIES", "3", int, minimum=0, maximum=10)
    return Settings(
        openrouter_api_key=_get_str("OPENROUTER_API_KEY", required=True),
        openrouter_model=_get_str(
            "OPENROUTER_MODEL", "nvidia/nemotron-3.5-lightning:free"
        ),
        openrouter_base_url=_get_str(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ),
        temperature=_get_number("LLM_TEMPERATURE", "0.6", float, minimum=0.0, maximum=2.0),
        max_tokens=_get_number("LLM_MAX_TOKENS", "2048", int, minimum=1),
        timeout_seconds=timeout,
        max_retries=retries,
        voice_timeout_seconds=_get_number("VOICE_TIMEOUT_SECONDS", str(timeout), float, minimum=1),
        voice_max_retries=_get_number("VOICE_MAX_RETRIES", str(retries), int, minimum=0, maximum=10),
        reasoning=reasoning,
        max_history_messages=_get_number("MAX_HISTORY_MESSAGES", "20", int, minimum=2),
        max_history_chars=_get_number("MAX_HISTORY_CHARS", "24000", int, minimum=1000),
        memory_enabled=_get_bool("MEMORY_ENABLED", True),
        memory_db_path=_resolve_path(_get_str("MEMORY_DB_PATH", "data/jarvis.db")),
        memory_max_facts=_get_number("MEMORY_MAX_FACTS", "12", int, minimum=1, maximum=50),
        tools_enabled=_get_bool("TOOLS_ENABLED", True),
        tool_max_steps=_get_number("TOOL_MAX_STEPS", "5", int, minimum=1, maximum=20),
        tools_disabled=frozenset(
            t.strip() for t in _get_str("TOOLS_DISABLED", "").split(",") if t.strip()),
        macos_enabled=_get_bool("MACOS_ENABLED", True),
        allowed_apps=_get_list("ALLOWED_APPS", DEFAULT_APPS),
        allowed_dirs=tuple(_resolve_path(d) for d in _get_list("ALLOWED_DIRS", DEFAULT_DIRS)),
        assistant_name=_get_str("ASSISTANT_NAME", "JARVIS") or "JARVIS",
        user_name=_get_str("USER_NAME", ""),
        log_level=log_level,
    )
