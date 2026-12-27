import os
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from config import ConfigError, VoiceSettings, load_voice_settings
from tests.test_recovery import make_app
from voice import VoiceInput, speak, spoken_text


class SpeechTests(unittest.TestCase):
    @patch("tools.macos._run")
    def test_local_open_and_disabled_tool(self, run):
        app = make_app(Mock())
        run.return_value.returncode = 0
        reply = app.respond("Open the Calculator app.")
        self.assertEqual(reply.tools_used, ["open_app"])
        self.assertEqual(reply.text, "Opened Calculator.")
        app.tools.policy.disabled.add("open_app")
        self.assertIn("couldn't open", app.respond("Launch Calculator").text)
        run.assert_called_once_with(["/usr/bin/open", "-a", "Calculator"])
        app.llm.chat.assert_not_called()

    @patch("sounddevice.InputStream")
    def test_only_addressed_interrupt_stops_playback(self, stream):
        stream.return_value.__enter__.return_value.read.return_value = (
            np.ones((1600, 1), dtype=np.float32), False)
        listener = VoiceInput()
        listener._model = Mock()
        listener._model.transcribe.side_effect = [
            ([SimpleNamespace(text="Stop at the next station.")], None),
            ([SimpleNamespace(text="Hey Jarvis, stop!")], None),
        ]
        process = Mock()
        process.poll.side_effect = [None] * 18 + [0]
        self.assertTrue(listener.monitor_reply(process, time.monotonic() + 10))
        self.assertEqual(listener._model.transcribe.call_count, 2)
        stream.return_value.__exit__.assert_called_once()

    @patch("voice.sys.platform", "darwin")
    @patch("voice.subprocess.Popen")
    def test_interrupt_reaps_say(self, popen):
        process = popen.return_value
        process.poll.return_value = None
        listener = Mock()
        listener.monitor_reply.return_value = True
        speak("**Hello**", listener=listener)
        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=1)
        self.assertEqual(popen.call_args.args[0][-1], "Hello")

    @patch("voice.sys.platform", "darwin")
    @patch("voice.subprocess.Popen")
    def test_echo_and_opt_out(self, popen):
        process = popen.return_value
        process.poll.return_value = process.wait.return_value = 0
        listener = Mock()
        speak("Try saying Jarvis, stop.", listener=listener)
        speak("Hello", settings=VoiceSettings(interrupt=False), listener=listener)
        listener.monitor_reply.assert_not_called()
        process.terminate.assert_not_called()

    def test_prose(self):
        self.assertEqual(spoken_text("## Try **this**\n[link](https://example.org)"),
                         "Try this\nlink")
        self.assertNotIn("print", spoken_text("```python\nprint(1)\n```"))

    @patch.dict(os.environ, {"VOICE_RATE": "190", "VOICE_NAME": "Rishi",
                             "VOICE_INTERRUPT": "false", "VOICE_LANGUAGE": "auto"})
    def test_settings(self):
        self.assertEqual(load_voice_settings(), VoiceSettings("Rishi", 190, "auto", False))
        os.environ["VOICE_RATE"] = "invalid"
        with self.assertRaises(ConfigError):
            load_voice_settings()
