"""Local macOS speech input and output for the terminal interface."""

from __future__ import annotations

import logging
import re
import subprocess
import sys
import time
from collections import deque

from difflib import get_close_matches

from config import VoiceSettings

log = logging.getLogger(__name__)


class VoiceError(RuntimeError):
    """A microphone, transcription, or speech output problem."""


# Match only at the beginning of an utterance. Whisper supplies punctuation.
_WAKE = re.compile(r"^hey[\s,.!?-]+jarvis\b[\s,.!?:—-]*", re.IGNORECASE)


class VoiceInput:
    """Record until the speaker pauses, then transcribe locally with Whisper."""

    def __init__(self, model_size: str = "base", *, sample_rate: int = 16_000,
                 silence_seconds: float = 0.9, max_seconds: float = 20.0,
                 start_timeout: float = 8.0, threshold: float = 0.008,
                 settings: VoiceSettings = VoiceSettings()) -> None:
        self.settings = settings
        self.app_names: list[str] = []
        self.model_size = model_size
        self.sample_rate = sample_rate
        self.silence_seconds = silence_seconds
        self.max_seconds = max_seconds
        self.start_timeout = start_timeout
        self.threshold = threshold
        self._model = None

    def listen(self) -> str:
        """Wait for speech, stop after silence, and return the recognized words."""
        print("Listening... speak now (Ctrl-C to cancel).")
        try:
            text = self._record()
        except KeyboardInterrupt:
            print("\nRecording cancelled.")
            return ""
        if text:
            print(f"You (voice): {text}")
        else:
            print("I didn’t catch that. Press Enter to try again.")
        return text

    def clarify_app(self, text: str, apps: list[str]) -> str | None:
        """Resolve a possible app mishearing before sending a voice turn."""
        match = re.fullmatch(
            r"(?:please,?\s+)?(open|launch|close|quit)\s+(?:the\s+)?"
            r"([\w-]+(?: [\w-]+){0,3}?)(?: app)?[.!?]*", text, re.I,
        )
        if not match or not apps:
            return text
        action, heard = (part.casefold() for part in match.groups())
        names = {app.casefold(): app for app in apps}
        app = names.get(heard)
        if not app:
            candidates = get_close_matches(heard, names, n=2, cutoff=0.65)
            if not candidates:
                return text  # Could be a file, folder or another kind of request.
            guess = names[candidates[0]] if len(candidates) == 1 else None
            question = (f"Did you mean {guess}?" if guess else
                        f"Which app did you mean, {names[candidates[0]]} or {names[candidates[1]]}?")
            print(f"JARVIS: {question}")
            speak(question, settings=self.settings)
            answer = self.listen().casefold().strip(" .!?")
            app = guess if answer in {"yes", "yeah", "yep", "correct"} else names.get(answer)
            if not app:
                print("Cancelled.")
                return None
        if action in {"close", "quit"}:
            return f"Close {app}."
        return f"Open {app}."

    def confirm_quit(self, app: str) -> bool:
        question = f"Quit {app} and all its windows? Say yes to confirm."
        print(f"JARVIS: {question}")
        speak(question, settings=self.settings)
        return self._record().casefold().strip(" .!?") == "yes"

    def wait_for_wake(self, *, follow_up: bool = False) -> str:
        """Discard unrelated speech locally. Ctrl-C returns control to the CLI."""
        self._load_model()
        while True:
            if follow_up:
                print('Listening for a follow-up (5s). Say "that’s all" to end '
                      'or "stop listening" to turn off wake mode.')
                text = self._record(start_timeout=5.0)
                follow_up = False
                request = _WAKE.sub("", text).strip()
                if request.casefold().strip(" .!?") in {
                    "that's all", "that’s all", "thats all", "cancel", "never mind", "nevermind"
                } or not text:
                    continue
            else:
                print('Waiting for "Hey Jarvis" (Ctrl-C to return to typing).')
                while True:
                    text = self._record(waking=True)
                    match = _WAKE.match(text)
                    if match:
                        request = text[match.end():]
                        break
            if not request:
                print("\aListening for your request... speak now.", flush=True)
                request = self._record()
                if not request:
                    print("No request heard.")
                    continue
            print(f"You (voice): {request}")
            return request

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel

            print(f"Loading Whisper {self.model_size} model (first use downloads it)...")
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        except Exception as exc:
            raise VoiceError(f"Could not load faster-whisper: {exc}") from exc

    def _record(self, *, waking: bool = False, start_timeout: float | None = None) -> str:
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise VoiceError(
                "Voice input needs sounddevice and numpy in this Python environment."
            ) from exc

        if start_timeout is None:
            start_timeout = self.start_timeout
        frame_samples = int(self.sample_rate * 0.1)
        frames: list[object] = []
        elapsed = 0.0
        quiet = 0.0
        heard_speech = False
        try:
            with sd.InputStream(samplerate=self.sample_rate, channels=1,
                                dtype="float32", blocksize=frame_samples) as stream:
                while elapsed < self.max_seconds:
                    audio, overflowed = stream.read(frame_samples)
                    if overflowed:
                        log.warning("Microphone input overflowed while recording")
                    chunk = audio[:, 0].copy()
                    frames.append(chunk)
                    duration = len(chunk) / self.sample_rate
                    elapsed += duration
                    level = float(np.sqrt(np.mean(np.square(chunk))))

                    if level >= self.threshold:
                        heard_speech = True
                        quiet = 0.0
                    elif heard_speech:
                        quiet += duration
                        if quiet >= self.silence_seconds:
                            break
                    elif waking:
                        # Keep 300 ms of lead-in without accumulating idle audio.
                        frames = frames[-3:]
                        elapsed = 0.0
                    elif elapsed >= start_timeout:
                        return ""
        except Exception as exc:
            raise VoiceError(f"Could not record from the microphone: {exc}") from exc

        if not heard_speech:
            return ""

        self._load_model()
        try:
            audio_data = np.concatenate(frames).astype(np.float32, copy=False)
            segments, _ = self._model.transcribe(
                audio_data,
                beam_size=3,
                language="en" if waking else (
                    None if self.settings.language == "auto" else self.settings.language),
                hotwords=", ".join(self.app_names) or None,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            return " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            raise VoiceError(f"Local speech transcription failed: {exc}") from exc

    def monitor_reply(self, process: subprocess.Popen, deadline: float) -> bool:
        """Only detect interruption locally. Never route playback audio into chat."""
        import numpy as np
        import sounddevice as sd

        self._load_model()
        block = self.sample_rate // 10
        frames = deque(maxlen=24)
        with sd.InputStream(samplerate=self.sample_rate, channels=1,
                            dtype="float32", blocksize=block) as stream:
            count = 0
            while process.poll() is None and time.monotonic() < deadline:
                audio, overflow = stream.read(block)
                if overflow:
                    frames.clear()
                frames.append(audio[:, 0].copy())
                count += 1
                if count % 6 or len(frames) < 12:
                    continue
                samples = np.concatenate(frames)
                if np.sqrt(np.mean(samples ** 2)) < self.threshold:
                    continue
                segments, _ = self._model.transcribe(
                    samples, language="en", beam_size=1, temperature=0,
                    condition_on_previous_text=False, without_timestamps=True,
                )
                if _STOP.search(" ".join(segment.text for segment in segments)):
                    return True
        return False


_STOP = re.compile(r"\bjarvis[\s,.:!?-]+(?:stop|pause|quiet)\b", re.I)


def spoken_text(text: str) -> str:
    """Keep the full Markdown on screen while reading the prose aloud."""
    text = re.sub(r"```.*?```", " Code is on screen. ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\(https?://[^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}|[-*])\s+", "", text)
    return text.replace("**", "").replace("`", "").strip()


def speak(text: str, *, settings: VoiceSettings = VoiceSettings(),
          listener: VoiceInput | None = None) -> None:
    """Play speech, stopping only our own say process on interruption."""
    if not text or sys.platform != "darwin":
        return
    words = spoken_text(text)
    if not words:
        return
    args = ["/usr/bin/say", "-r", str(settings.rate)]
    if settings.name:
        args.extend(["-v", settings.name])
    args.extend(["--", words])
    try:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL)
        deadline = time.monotonic() + 180
        try:
            if listener and settings.interrupt and not _STOP.search(words):
                try:
                    if listener.monitor_reply(process, deadline):
                        print("[voice] Speech interrupted.")
                        return
                except Exception as exc:
                    log.warning("Voice interruption unavailable: %s", exc)
            if process.wait(timeout=max(0, deadline - time.monotonic())):
                raise VoiceError("Speech failed. Check VOICE_NAME with say -v '?'.")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    except (OSError, subprocess.SubprocessError) as exc:
        raise VoiceError(f"macOS speech output failed: {exc}") from exc
