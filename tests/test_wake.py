import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, call, patch

import main
from voice import VoiceError, VoiceInput


class WakeTests(unittest.TestCase):
    def test_only_leading_phrase_activates(self):
        voice = VoiceInput()
        voice._model = Mock()
        with patch.object(voice, "_record", side_effect=[
            "", "private conversation", "say hey Jarvis", "Hey Jarvison",
            "HEY, Jarvis! What time is it?",
        ]) as record, redirect_stdout(io.StringIO()) as output:
            self.assertEqual(voice.wait_for_wake(), "What time is it?")
        self.assertNotIn("private conversation", output.getvalue())
        self.assertEqual(record.call_args_list, [call(waking=True)] * 5)

    def test_standalone_and_timeout_rearm(self):
        voice = VoiceInput()
        voice._model = Mock()
        with patch.object(voice, "_record", side_effect=[
            "Hey Jarvis.", "", "ignored", "Hey, Jarvis?", "Open Notes",
        ]) as record, redirect_stdout(io.StringIO()):
            self.assertEqual(voice.wait_for_wake(), "Open Notes")
        self.assertEqual(record.call_args_list, [
            call(waking=True), call(), call(waking=True), call(waking=True), call(),
        ])

    def run_cli(self, commands, requests, *, start_awake=False):
        app = Mock(memory=None, tools=None)
        app.start.return_value = 0
        app.llm.voice_turn.return_value = main.nullcontext()
        app.respond.return_value = Mock(ok=True, text="Done")
        with (patch.object(main, "build_app", return_value=(app, "Jarvis")),
              patch.object(main, "VoiceInput") as factory,
              patch.object(main, "speak") as speak,
              patch("builtins.input", side_effect=commands),
              redirect_stdout(io.StringIO())):
            voice = factory.return_value
            voice.wait_for_wake.side_effect = requests
            voice.listen.return_value = "Manual"
            self.assertEqual(main.main(start_awake=start_awake), 0)
        return app, voice, speak

    @patch("main.sys.stdin.isatty", return_value=True)
    def test_interactive_start_needs_no_enter(self, isatty):
        app, voice, _ = self.run_cli(["/exit"], ["Hello", "Second", "Stop listening."],
                                     start_awake=None)
        self.assertEqual(app.respond.call_args_list, [call("Hello"), call("Second")])
        self.assertEqual(voice.wait_for_wake.call_args_list,
                         [call(follow_up=False), call(follow_up=True), call(follow_up=True)])

    def test_rearms_and_ctrl_c_restores_manual_input(self):
        app, voice, speak = self.run_cli(
            ["/wake on", "", "Typed", "/exit"], ["Hello", "/exit", KeyboardInterrupt]
        )
        self.assertEqual(voice.wait_for_wake.call_count, 3)
        self.assertEqual(app.respond.call_args_list,
                         [call("Hello"), call("/exit"), call("Manual"), call("Typed")])
        self.assertEqual(speak.call_count, 4)

    def test_microphone_failure_returns_to_keyboard(self):
        app, voice, _ = self.run_cli(
            ["/wake on", "Typed", "/exit"], [VoiceError("Unavailable")]
        )
        voice.wait_for_wake.assert_called_once()
        app.respond.assert_called_once_with("Typed")

    def test_voice_off_prevents_listening(self):
        _, voice, _ = self.run_cli(["/voice off", "/wake on", "", "/exit"], [])
        voice.wait_for_wake.assert_not_called()
        voice.listen.assert_not_called()

class ClarificationTests(unittest.TestCase):
    @patch("voice.speak")
    def test_close_calibrator(self, speak):
        voice = VoiceInput()
        with patch.object(voice, "listen", return_value="Yes.") as listen:
            self.assertEqual(voice.clarify_app("close the calibrator.", ["Calculator"]), "Close Calculator.")
        listen.assert_called_once()
        self.assertEqual(speak.call_args_list[0], call("Did you mean Calculator?", settings=voice.settings))
        speak.assert_called_once()

    @patch("voice.speak")
    def test_open_requires_confirmation_or_exact_correction(self, speak):
        voice = VoiceInput()
        for answer, result in [("Yes!", "Open Calculator."), ("Notes.", "Open Notes."),
                               ("No.", None), ("", None), ("maybe", None)]:
            with self.subTest(answer=answer), patch.object(voice, "listen", return_value=answer):
                self.assertEqual(voice.clarify_app("Open calibrator.", ["Calculator", "Notes"]),
                                 result)

    def test_unambiguous_speech(self):
        for text in ["Open Calculator.", "What is my battery?", "Open my downloads folder"]:
            self.assertEqual(VoiceInput().clarify_app(text, ["Calculator"]), text)
