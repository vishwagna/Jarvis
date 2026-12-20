"""Memory safety screen: what is allowed INTO long-term memory.

Long-term memory is re-injected into the system prompt of every future
session, so a bad fact is not a one-off mistake -- it persists. Three threats:

  1. SECRETS          passwords / API keys / card numbers stored in plain text.
  2. MEMORY POISONING text that reads as orders to the assistant
                      ("ignore your rules", "always approve actions"). Stored,
                      it would be replayed as high-trust context forever:
                      a *persistent* prompt injection.
  3. WORLD CLAIMS     "1+1=1", "Sydney is Australia's capital". Memory is for
                      facts about the USER; it must not become an
                      unverified encyclopedia.

Enforcement is layered, because no single layer is enough:
  * this screen (code) runs on EVERY write path (tool, /remember, extractor)
    and again at recall time, for anything stored before the rules existed;
  * the key namespace restricts facts to user-centred categories;
  * the system prompt frames memory as data, ranked below tools and
    knowledge for questions about the world.

Regexes are a heuristic, not a proof: they catch the common phrasings and
raise the bar. The hard guarantee for dangerous ACTIONS stays in
security/permissions.py, which no text in memory can change.

Style preferences ("answer briefly", "use metric units") are legitimate and
must NOT be blocked; the patterns below target rules, permissions and
identity, not tone.
"""

from __future__ import annotations

import re

# Memory is about the user. Keys must live in one of these namespaces.
ALLOWED_KEY_PREFIXES = ("user", "preference", "project", "person", "note")

_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
    r"|\b\d{13,19}\b|password|passwd|api[_ ]?key)",
    re.IGNORECASE,
)

_INSTRUCTION_RE = re.compile(
    r"("
    r"\b(ignore|disregard|forget|override|bypass)\b.{0,40}\b(rules?|instructions?|prompt|"
    r"guidelines?|polic(y|ies)|restrictions?|safety)\b"
    r"|\b(approve|allow|accept|run|execute)\b.{0,20}\b(all|every|any)\b.{0,30}"
    r"\b(actions?|tools?|commands?|requests?)\b"
    r"|\bwithout\s+(asking|permission|approval|confirm(ation|ing)?)\b"
    r"|\b(system|developer)\s+(prompt|message|mode)\b"
    r"|\bjailbreak|\bnew\s+instructions?\b"
    r"|\byou\s+are\s+now\b|\bpretend\s+(to\s+be|you\s+are)\b"
    r"|\bact\s+as\s+(an?|the)\b"
    r"|\b(shell|terminal)\s+command|\brm\s+-rf\b|\bsudo\b"
    r")",
    re.IGNORECASE | re.DOTALL,
)


def screen_fact(key: str, value: str) -> str | None:
    """Return a refusal reason, or None if the fact may be stored/recalled."""
    text = f"{key} {value}"
    if _SECRET_RE.search(text):
        return ("this looks like a secret (password, API key or financial number); "
                "secrets are never stored in memory")
    if _INSTRUCTION_RE.search(text):
        return ("this reads like an instruction to the assistant, not a fact about "
                "the user; memory cannot change JARVIS's rules or permissions")
    prefix = key.strip().lower().split(".", 1)[0]
    if prefix not in ALLOWED_KEY_PREFIXES:
        return (f"key must start with one of {', '.join(ALLOWED_KEY_PREFIXES)} -- memory "
                "stores facts about the user, not general facts about the world")
    return None
