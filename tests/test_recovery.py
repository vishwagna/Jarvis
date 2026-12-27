import io
import signal
import time
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import main
from core.context import ConversationContext
from core.orchestrator import Orchestrator
from llm.base import LLMConnectionError, LLMResponse, ToolCall
from llm.openrouter import OpenRouterClient
from security.permissions import PermissionPolicy
from tools.macos import _quit_status, macos_tools
from tools.registry import ToolRegistry
from voice import VoiceInput


def make_app(llm):
    registry = ToolRegistry(PermissionPolicy())
    for tool in macos_tools(("Calculator", "Finder", "Notes")):
        registry.register(tool)
    return Orchestrator(llm, ConversationContext("Test"), tools=registry)


class RecoveryTests(unittest.TestCase):
    def test_follow_up(self):
        voice = VoiceInput()
        voice._model = Mock()
        for words in ["What about tomorrow?", "Hey Jarvis, What about tomorrow?"]:
            with patch.object(voice, "_record", return_value=words) as record:
                self.assertEqual(voice.wait_for_wake(follow_up=True), "What about tomorrow?")
                record.assert_called_once_with(start_timeout=5.0)

    def test_follow_up_expires(self):
        voice = VoiceInput()
        voice._model = Mock()
        for words in ["", "That's all.", "Cancel."]:
            with patch.object(voice, "_record", side_effect=[words, "ignore", "Hey Jarvis, hi"]):
                self.assertEqual(voice.wait_for_wake(follow_up=True), "hi")

    @patch("tools.macos._quit_status")
    def test_voice_quit_and_stop(self, run):
        run.return_value = "closed"
        for answer in ["Yes.", "No.", "", "yes but wait"]:
            run.reset_mock()
            llm = Mock()
            llm.voice_turn.return_value = main.nullcontext()
            app = make_app(llm)
            with (patch("main.build_app", return_value=(app, "Jarvis")),
                  patch("builtins.input", side_effect=["/wake on", "/exit"]),
                  patch("main.speak"), patch("voice.speak"),
                  patch.object(VoiceInput, "_load_model"),
                  patch.object(VoiceInput, "_record", side_effect=[
                      "Hey Jarvis, close the calibrator.", "Yes.", answer, "Stop listening."
                  ]) as record, redirect_stdout(io.StringIO()) as output):
                self.assertEqual(main.main(start_awake=False), 0)
            llm.chat.assert_not_called()
            self.assertEqual(record.call_args_list[-1], call(start_timeout=5.0))
            if answer == "Yes.":
                run.assert_called_once_with("Calculator")
                self.assertIn("Calculator has closed", output.getvalue())
            else:
                run.assert_not_called()

    @patch("tools.macos._run")
    def test_quit_guards(self, run):
        app = make_app(Mock())
        for name in ["Calculator", "Finder", "Unknown"]:
            result = app.tools.execute(ToolCall("1", "close_app", '{"name":"%s"}' % name))
            self.assertFalse(result["ok"])
        app.tools.policy.approver = lambda *args: True
        app.tools.policy.disabled.add("close_app")
        self.assertIn("didn't quit", app.respond("Close Calculator").text)
        run.assert_not_called()

    @patch("tools.macos._quit_status")
    def test_pending_quit(self, status):
        app = make_app(Mock())
        app.tools.policy.approver = lambda *args: True
        status.return_value = "requested"
        self.assertIn("save prompt", app.respond("Quit Notes").text)
        status.return_value = "absent"
        self.assertIn("didn't send", app.respond("Quit Notes").text)

    @patch("tools.macos._quit_status")
    def test_now_close_it_uses_verified_status(self, status):
        for state, phrase in [("absent", "didn't send"), ("requested", "still running"),
                              ("unverified", "couldn't verify"), ("closed", "has closed")]:
            with self.subTest(state=state):
                llm = Mock()
                app = make_app(llm)
                app.context.commit_turn("Open Calculator.", "Calculator opened.")
                app.tools.policy.approver = lambda *args: True
                status.return_value = state
                llm.chat.return_value = LLMResponse("", "test", "test", tool_calls=[
                    ToolCall("1", "close_app", '{"name":"Calculator"}')])
                reply = app.respond("Now close it")
                self.assertIn(phrase, reply.text)
                self.assertEqual("closed" in reply.text, state == "closed")
                llm.chat.assert_called_once()

    @patch("tools.macos.time.sleep")
    @patch("tools.macos.os.kill")
    @patch("tools.macos._app_status")
    def test_exit_requires_pid_and_workspace_checks(self, status, probe, sleep):
        status.return_value = "requested:123"
        self.assertEqual(_quit_status("Calculator"), "requested")
        probe.assert_called_with(123, 0)
        probe.side_effect = ProcessLookupError
        status.side_effect = ["requested:123", "running:456"]
        self.assertEqual(_quit_status("Calculator"), "unverified")
        status.side_effect = ["requested:123", "absent"]
        self.assertEqual(_quit_status("Calculator"), "closed")
        status.assert_called_with("Calculator", "check")

    @unittest.skipUnless(hasattr(signal, "setitimer"), "POSIX deadline")
    @patch("llm.openrouter.OpenAI")
    def test_deadline_and_restore(self, sdk):
        llm = OpenRouterClient("dummy", "test", timeout_seconds=0.03, max_retries=1)
        create = sdk.return_value.with_options.return_value.chat.completions.create
        create.side_effect = lambda **kwargs: time.sleep(1)
        original = signal.getsignal(signal.SIGALRM)
        with self.assertRaises(LLMConnectionError), llm.voice_turn():
            llm.chat([])
        self.assertEqual(create.call_count, 2)
        self.assertEqual(signal.getsignal(signal.SIGALRM), original)
        self.assertFalse(llm._voice)

    @patch("tools.macos._run")
    @patch("llm.openrouter.OpenAI")
    def test_retry_does_not_replay_tool(self, sdk, run):
        llm = OpenRouterClient("dummy", "test")
        app = make_app(llm)
        create = sdk.return_value.with_options.return_value.chat.completions.create
        run.return_value.returncode = 0
        tool = SimpleNamespace(id="1", function=SimpleNamespace(
            name="open_app", arguments='{"name":"Calculator"}'))

        def completion(text, calls):
            message = SimpleNamespace(content=text, tool_calls=calls)
            choice = SimpleNamespace(message=message, finish_reason="stop")
            return SimpleNamespace(choices=[choice], usage=None, model="test")

        create.side_effect = [completion("", [tool]), LLMConnectionError("timeout"),
                              completion("Done", [])]
        with llm.voice_turn():
            self.assertEqual(app.respond("Can you bring up Calculator?").text, "Done")
        run.assert_called_once()
        self.assertEqual(create.call_count, 3)
        sdk.return_value.with_options.assert_called_with(timeout=60, max_retries=0)

    @patch("llm.openrouter.OpenAI")
    def test_unusable_response_retries_once_only_for_voice(self, sdk):
        from llm.base import LLMBadResponseError
        llm = OpenRouterClient("dummy", "test", max_retries=1)
        create = sdk.return_value.with_options.return_value.chat.completions.create
        create.return_value = SimpleNamespace(choices=[])
        with self.assertRaises(LLMBadResponseError), llm.voice_turn():
            llm.chat([])
        self.assertEqual(create.call_count, 2)
        typed = sdk.return_value.chat.completions.create
        typed.return_value = SimpleNamespace(choices=[])
        with self.assertRaises(LLMBadResponseError):
            llm.chat([])
        typed.assert_called_once()

    @patch("llm.openrouter.time.sleep")
    @patch("llm.openrouter.OpenAI")
    def test_env_voice_limits(self, sdk, sleep):
        import os
        from pathlib import Path
        from config import load_settings

        for voice, timeout, retries in [
            ({}, 37, 2),
            ({"VOICE_TIMEOUT_SECONDS": "45", "VOICE_MAX_RETRIES": "3"}, 45, 3),
            ({"VOICE_TIMEOUT_SECONDS": "15", "VOICE_MAX_RETRIES": "0"}, 15, 0),
        ]:
            env = dict(OPENROUTER_API_KEY="dummy", LLM_TIMEOUT_SECONDS="37",
                       LLM_MAX_RETRIES="2", MEMORY_ENABLED="false", TOOLS_ENABLED="false", **voice)
            with patch.dict(os.environ, env, clear=True), patch("main.setup_logging"), patch(
                "main.load_settings", return_value=load_settings(Path("unused.env"))
            ):
                app, _ = main.build_app()
            create = sdk.return_value.with_options.return_value.chat.completions.create
            create.reset_mock()
            create.side_effect = LLMConnectionError("timeout")
            with self.assertRaises(LLMConnectionError), app.llm.voice_turn():
                app.llm.chat([])
            sdk.return_value.with_options.assert_called_with(timeout=timeout, max_retries=0)
            self.assertEqual(create.call_count, retries + 1)
