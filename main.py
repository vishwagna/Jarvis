"""JARVIS -- text interface (Phase 1 engine, Phase 2 memory, Phase 3 tools,
Phase 4 macOS automation).

Run from inside the jarvis/ folder:

    python main.py

main.py is only *wiring* (composition root): load config, set up logging,
build the objects, run the REPL. No business logic lives here, so a voice or
desktop front-end can later reuse the exact same Orchestrator.
"""

from __future__ import annotations

from contextlib import nullcontext
import logging
import sys

from config import SCRIPTS_DIR, ConfigError, load_settings, load_voice_settings
from core.context import ConversationContext
from core.orchestrator import Orchestrator
from core.prompts import build_system_prompt
from llm.openrouter import OpenRouterClient
from logging_config import setup_logging
from memory.database import Database
from memory.extractor import FactExtractor
from memory.manager import MemoryManager
from memory.safety import screen_fact
from security.permissions import PermissionPolicy
from tools.builtin import builtin_tools
from tools.files import file_tools
from tools.macos import macos_tools
from tools.memory_tools import memory_tools
from tools.registry import ToolRegistry
from tools.scripts import script_tools
from voice import VoiceError, VoiceInput, speak

log = logging.getLogger("jarvis")

HELP = """Commands:
  /help            show this help
  /model           show the current model
  /model <id>      switch model (e.g. /model nvidia/nemotron-3-ultra-550b-a55b:free)
  /reasoning       show the current reasoning level
  /reasoning <lvl> set thinking: default | off | minimal | low | medium | high
  /voice           show voice mode (on or off)
  /voice on|off    enable or disable spoken replies and Enter-to-talk
  /wake on         listen for "Hey Jarvis" and 5s follow-ups (Ctrl-C to stop)
  /reset           clear this conversation (long-term memory is kept)
  /memories        list what JARVIS remembers about you
  /remember <text> save a fact now
  /forget <id>     delete a remembered fact (id from /memories)
  /tools           list the tools JARVIS can use
  /history         show the conversation so far
  /usage           token usage for this session
  /exit            quit (Ctrl-D also works)"""


def cli_approver(name: str, args: dict, note: str) -> bool:
    """Human-in-the-loop gate for CONFIRM-risk tools. Default answer is NO."""
    shown = ", ".join(f"{k}={v!r}" for k, v in args.items())
    print(f"\n  [approval] JARVIS wants to run {name}({shown}).")
    if note:
        print(f"             {note}")
    answer = input("             Allow? [y/N] ")
    return answer.strip().lower() in ("y", "yes")


def show_tool_call(call, output: dict) -> None:
    status = "ok" if output.get("ok") else f"failed: {output.get('error')}"
    if call.name == "close_app" and output.get("ok"):
        status = output["result"]["status"]
        log.info("Quit status: %s", status)
    print(f"  [tool] {call.name} -> {status}")


def build_app() -> tuple[Orchestrator, str]:
    settings = load_settings()
    setup_logging(settings.log_level)
    log.info("Starting with %r", settings)

    llm = OpenRouterClient(
        api_key=settings.openrouter_api_key,
        model=settings.openrouter_model,
        base_url=settings.openrouter_base_url,
        temperature=settings.temperature,
        max_tokens=settings.max_tokens,
        timeout_seconds=settings.timeout_seconds,
        max_retries=settings.max_retries,
        voice_timeout_seconds=settings.voice_timeout_seconds,
        voice_max_retries=settings.voice_max_retries,
        app_title=settings.assistant_name,
        reasoning=settings.reasoning,
    )
    context = ConversationContext(
        build_system_prompt(settings.assistant_name, settings.user_name),
        max_messages=settings.max_history_messages,
        max_chars=settings.max_history_chars,
    )

    memory = extractor = None
    if settings.memory_enabled:
        try:
            memory = MemoryManager(Database(settings.memory_db_path),
                                   max_facts=settings.memory_max_facts)
            extractor = FactExtractor(llm, memory)
        except Exception:
            log.exception("Could not open memory DB; continuing without memory")
            print("[warning] Long-term memory unavailable -- see data/logs/jarvis.log")

    registry = None
    if settings.tools_enabled:
        registry = ToolRegistry(PermissionPolicy(approver=cli_approver,
                                                 disabled=set(settings.tools_disabled)))
        tools = builtin_tools() + (memory_tools(memory) if memory else [])
        if settings.macos_enabled and sys.platform == "darwin":
            tools += (macos_tools(settings.allowed_apps, settings.allowed_dirs)
                      + file_tools(settings.allowed_dirs) + script_tools(SCRIPTS_DIR))
        for tool in tools:
            registry.register(tool)
        log.info("Tools registered: %s", [t.name for t in registry.tools()])

    jarvis = Orchestrator(llm, context, memory, extractor, registry,
                          max_tool_steps=settings.tool_max_steps,
                          on_tool_call=show_tool_call)
    return jarvis, settings.assistant_name


def handle_command(line: str, jarvis: Orchestrator) -> bool:
    """Handle a /command. Returns False when the app should exit."""
    cmd, _, arg = line.partition(" ")
    cmd, arg = cmd.lower(), arg.strip()

    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/help":
        print(HELP)
    elif cmd == "/model":
        if arg:
            jarvis.llm.set_model(arg)
            print(f"Model set to {arg}")
        else:
            print(f"Current model: {jarvis.llm.model}")
    elif cmd == "/reasoning":
        if arg:
            try:
                jarvis.llm.set_reasoning(arg)
                print(f"Reasoning set to {arg}")
            except ValueError as exc:
                print(exc)
        else:
            print(f"Current reasoning: {jarvis.llm.reasoning}")
    elif cmd == "/reset":
        jarvis.reset()
        print("Conversation cleared.")
    elif cmd in ("/memories", "/remember", "/forget") and not jarvis.memory:
        print("Long-term memory is disabled (MEMORY_ENABLED=false or DB error).")
    elif cmd == "/memories":
        facts = jarvis.memory.list_facts()
        if not facts:
            print("(nothing remembered yet)")
        for f in facts:
            flag = "  (quarantined: not used -- /forget it)" if screen_fact(f.key, f.value) else ""
            print(f"  [{f.id}] {f.category:<10} {f.key}: {f.value}{flag}")
    elif cmd == "/remember":
        if not arg:
            print("Usage: /remember <text>")
        else:
            try:
                fact = jarvis.memory.remember_note(arg)
                print(f"Saved [{fact.id}] {fact.value}")
            except ValueError as exc:
                print(f"Not saved: {exc}")
    elif cmd == "/forget":
        if not arg.isdigit():
            print("Usage: /forget <id>   (ids are shown by /memories)")
        elif jarvis.memory.delete_fact(int(arg)):
            print(f"Forgot fact {arg}.")
        else:
            print(f"No fact with id {arg}.")
    elif cmd == "/tools":
        if not jarvis.tools:
            print("Tools are disabled (TOOLS_ENABLED=false).")
        else:
            for t in jarvis.tools.tools():
                off = " (disabled)" if t.name in jarvis.tools.policy.disabled else ""
                print(f"  {t.name:<22} {t.risk.value:<8}{off}")
    elif cmd == "/history":
        if not jarvis.context.turns:
            print("(empty)")
        for m in jarvis.context.turns:
            print(f"{m['role']:>9}: {m['content']}")
    elif cmd == "/usage":
        s = jarvis.stats
        print(f"llm_calls={s.requests} tool_calls={s.tool_calls} failures={s.failures} "
              f"prompt_tokens={s.usage.prompt_tokens} "
              f"completion_tokens={s.usage.completion_tokens} "
              f"(reasoning={s.usage.reasoning_tokens}) "
              f"total={s.usage.total_tokens}")
    else:
        print(f"Unknown command {cmd}. Type /help.")
    return True


def main(*, start_awake: bool | None = None) -> int:
    try:
        jarvis, name = build_app()
        speech = load_voice_settings()
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if jarvis.memory and jarvis.memory.pending_messages(limit=1):
        print("Saving memories from your last session...")
    recovered = jarvis.start()
    if recovered:
        print(f"(learned {recovered} fact(s) from your last session)")

    print(f"{name} online ({jarvis.llm.model}, reasoning={jarvis.llm.reasoning}). "
          "Type /help for commands in keyboard mode.")

    voice_enabled = True
    voice_input = VoiceInput(settings=speech)
    apps = set()
    follow_up = False

    def approve(tool_name, args, note):
        if not typed and tool_name == "close_app":
            return voice_input.confirm_quit(args["name"])
        return cli_approver(tool_name, args, note)

    if jarvis.tools:
        jarvis.tools.policy.approver = approve
        for tool in jarvis.tools.tools():
            if tool.name in {"open_app", "close_app"} and tool.name not in jarvis.tools.policy.disabled:
                apps.update(tool.parameters["properties"]["name"]["enum"])
    voice_input.app_names = sorted(apps)
    waking = sys.stdin.isatty() if start_awake is None else start_awake
    wake_notice = ("Wake mode on. Say ‘Hey Jarvis’ to begin. For 5 seconds after each reply, "
                   "speech can be sent to the model without a wake word. Ctrl-C returns to typing.")
    if speech.interrupt:
        wake_notice += " Say ‘Jarvis, stop’ during a reply to interrupt."
    if waking:
        print(wake_notice)

    while True:
        typed = False
        if waking:
            try:
                line = voice_input.wait_for_wake(follow_up=follow_up)
                follow_up = False
                if line.casefold().strip(" .!?") == "stop listening":
                    waking = False
                    print("Wake mode off.")
                    continue
            except (KeyboardInterrupt, VoiceError) as exc:
                waking = follow_up = False
                print(f"\n[voice] {exc}" if isinstance(exc, VoiceError) else "")
                print("Wake mode off.")
                continue
        else:
            try:
                line = input("You (Enter to talk): " if voice_enabled else "You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            typed = bool(line)
            if not typed and voice_enabled:
                try:
                    line = voice_input.listen()
                except VoiceError as exc:
                    print(f"[voice] {exc}")
                    continue
            if not line:
                continue
        if not typed and apps:
            try:
                line = voice_input.clarify_app(line, sorted(apps))
            except KeyboardInterrupt:
                waking = False
                print("\nCancelled. Wake mode off.")
                continue
            except VoiceError as exc:
                print(f"[voice] {exc}")
                continue
            if not line:
                continue
        if typed and line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd.lower() == "/wake":
                if arg.strip().lower() != "on":
                    print("Wake mode off. Type /wake on to start, Ctrl-C to stop.")
                elif not voice_enabled:
                    print("Enable voice with /voice on first.")
                else:
                    print(wake_notice)
                    waking = True
                continue
            if cmd.lower() == "/voice":
                arg = arg.strip().lower()
                if arg in {"on", "off"}:
                    voice_enabled = arg == "on"
                    print(f"Voice mode {'on' if voice_enabled else 'off'}.")
                elif not arg:
                    print(f"Voice mode: {'on' if voice_enabled else 'off'}")
                else:
                    print("Usage: /voice [on|off]")
                continue
            if not handle_command(line, jarvis):
                break
            continue

        try:
            with nullcontext() if typed else jarvis.llm.voice_turn():
                reply = jarvis.respond(line)
        except VoiceError as exc:
            print(f"[voice] {exc}")
            waking = False
            continue
        except KeyboardInterrupt:
            waking = False
            print("\n(interrupted)")
            continue
        except Exception:  # last-resort guard: log it, keep the session alive
            log.exception("Unhandled error while responding")
            print("[error] Unexpected failure -- see data/logs/jarvis.log")
            continue

        prefix = name if reply.ok else "[error]"
        print(f"\n{prefix}: {reply.text}\n")
        if voice_enabled and reply.text:
            try:
                speak(reply.text, settings=speech, listener=voice_input if waking else None)
                follow_up = waking and reply.ok
            except KeyboardInterrupt:
                waking = False
                print("\nVoice interrupted. Wake mode off.")
            except VoiceError as exc:
                print(f"[voice] {exc}")

    if jarvis.memory:
        print("Saving memories...")
        try:
            saved = jarvis.close()
            print(f"(remembered {saved} new fact(s))" if saved else "(nothing new to remember)")
        except KeyboardInterrupt:
            print("\n(skipped -- will finish at next startup)")

    s = jarvis.stats
    log.info("Session end: requests=%d failures=%d tokens=%d",
             s.requests, s.failures, s.usage.total_tokens)
    print(f"Goodbye. ({s.usage.total_tokens} tokens used this session)")
    return 0


if __name__ == "__main__":
    sys.exit(main(start_awake=False if "--text" in sys.argv[1:] else None))
