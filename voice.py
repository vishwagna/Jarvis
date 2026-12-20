"""Local macOS speech input and output for the terminal interface."""

from __future__ import annotations

import logging
import subprocess
import sys

log = logging.getLogger(__name__)


class VoiceError(RuntimeError):
    """A microphone, transcription, or speech output problem."""


class VoiceInput:
    """Record until the speaker pauses, then transcribe locally with Whisper."""

    def __init__(self, model_size: str = "base", *, sample_rate: int = 16_000,
                 silence_seconds: float = 1.2, max_seconds: float = 20.0,
                 start_timeout: float = 8.0, threshold: float = 0.008) -> None:
        self.model_size = model_size
        self.sample_rate = sample_rate
        self.silence_seconds = silence_seconds
        self.max_seconds = max_seconds
        self.start_timeout = start_timeout
        self.threshold = threshold
        self._model = None

    def listen(self) -> str:
        """Wait for speech, stop after silence, and return the recognized words."""
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError as exc:
            raise VoiceError(
                "Voice input needs sounddevice and numpy in this Python environment."
            ) from exc

        frame_samples = int(self.sample_rate * 0.1)
        frames: list[object] = []
        elapsed = 0.0
        quiet = 0.0
        heard_speech = False
        print("Listening... speak now (Ctrl-C to cancel).")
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
                    elif elapsed >= self.start_timeout:
                        print("No speech detected.")
                        return ""
        except KeyboardInterrupt:
            print("\nRecording cancelled.")
            return ""
        except Exception as exc:
            raise VoiceError(f"Could not record from the microphone: {exc}") from exc

        if not heard_speech:
            return ""

        try:
            if self._model is None:
                from faster_whisper import WhisperModel

                print(f"Loading Whisper {self.model_size} model (first use downloads it)...")
                self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            audio_data = np.concatenate(frames).astype(np.float32, copy=False)
            segments, _ = self._model.transcribe(
                audio_data,
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except ImportError as exc:
            raise VoiceError(
                "Voice input needs faster-whisper in this Python environment."
            ) from exc
        except Exception as exc:
            raise VoiceError(f"Local speech transcription failed: {exc}") from exc

        if text:
            print(f"You (voice): {text}")
        else:
            print("I didn’t catch that. Press Enter to try again.")
        return text


def speak(text: str) -> None:
    """Speak a reply with the built-in macOS `say` command."""
    if not text or sys.platform != "darwin":
        return
    try:
        subprocess.run(["say", text], check=True, timeout=180)
    except (OSError, subprocess.SubprocessError) as exc:
        raise VoiceError(f"macOS speech output failed: {exc}") from exc
