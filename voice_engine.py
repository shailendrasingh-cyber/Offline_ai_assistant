"""Push-to-talk recording, offline transcription, and clipboard typing."""

from __future__ import annotations

import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np
import pyautogui
import pyperclip
import sounddevice as sd
from faster_whisper import WhisperModel
from pynput import keyboard
from scipy.io import wavfile
from scipy.signal import resample_poly


VoiceCallback = Callable[[str, str], None]


class VoiceEngine:
    MAX_RECORD_SECONDS = 90
    TARGET_SAMPLE_RATE = 16_000

    def __init__(self, whisper_path: Path, callback: VoiceCallback) -> None:
        self.whisper_path = whisper_path
        self.callback = callback
        self._lock = threading.RLock()
        self._model_lock = threading.Lock()
        self._pressed: set[object] = set()
        self._trigger: str | None = None
        self._stream: sd.InputStream | None = None
        self._chunks: list[np.ndarray] = []
        self._sample_rate = self.TARGET_SAMPLE_RATE
        self._recording = False
        self._finishing = False
        self._recording_timer: threading.Timer | None = None
        self._model: WhisperModel | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice")
        self._listener = keyboard.Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.start()

    def _notify(self, event: str, message: str) -> None:
        self.callback(event, message)

    @staticmethod
    def _is_key(key: object, candidates: tuple[object, ...]) -> bool:
        return any(key == candidate for candidate in candidates)

    def _on_press(self, key: object) -> None:
        with self._lock:
            self._pressed.add(key)
            right_alt = self._is_key(key, (keyboard.Key.alt_r, keyboard.Key.alt_gr))
            ctrl_down = self._is_key(keyboard.Key.ctrl_l, tuple(self._pressed)) or self._is_key(
                keyboard.Key.ctrl_r, tuple(self._pressed)
            )
            shift_down = self._is_key(keyboard.Key.shift, tuple(self._pressed)) or self._is_key(
                keyboard.Key.shift_r, tuple(self._pressed)
            )
            v_down = self._is_v_key(key)
            chord_down = ctrl_down and shift_down and (v_down or any(
                self._is_v_key(pressed) for pressed in self._pressed
            ))
            should_start = self._trigger is None and (right_alt or chord_down)
            if should_start:
                self._trigger = "alt" if right_alt else "chord"
        if should_start:
            self._begin_recording()

    def _on_release(self, key: object) -> None:
        with self._lock:
            trigger = self._trigger
            self._pressed.discard(key)
            right_alt_released = trigger == "alt" and self._is_key(
                key, (keyboard.Key.alt_r, keyboard.Key.alt_gr)
            )
            ctrl_down = any(k in self._pressed for k in (keyboard.Key.ctrl_l, keyboard.Key.ctrl_r))
            shift_down = any(k in self._pressed for k in (keyboard.Key.shift, keyboard.Key.shift_r))
            v_down = any(
                self._is_v_key(pressed) for pressed in self._pressed
            )
            chord_released = trigger == "chord" and not (ctrl_down and shift_down and v_down)
            should_stop = right_alt_released or chord_released
            if should_stop:
                self._trigger = None
        if should_stop:
            self._finish_recording()

    def _begin_recording(self) -> None:
        with self._lock:
            if self._recording:
                return
            self._chunks = []
            self._finishing = False
            try:
                input_device = sd.query_devices(kind="input")
                self._sample_rate = int(input_device["default_samplerate"])
                self._stream = sd.InputStream(
                    samplerate=self._sample_rate,
                    channels=1,
                    dtype="float32",
                    callback=self._audio_callback,
                )
                self._stream.start()
            except (sd.PortAudioError, KeyError, ValueError) as exc:
                self._stream = None
                self._notify("error", f"Could not start microphone recording: {exc}")
                return
            self._recording = True
        self._notify("recording", "Listening... release the hotkey to finish.")
        timer = threading.Timer(self.MAX_RECORD_SECONDS, self._finish_recording)
        timer.daemon = True
        self._recording_timer = timer
        timer.start()

    @staticmethod
    def _is_v_key(key: object) -> bool:
        if not isinstance(key, keyboard.KeyCode):
            return False
        return (key.char or "").lower() == "v" or key.vk == 86

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: object, status: object) -> None:
        if status:
            self._notify("status", f"Microphone warning: {status}")
        with self._lock:
            if self._recording:
                self._chunks.append(indata.copy())

    def _finish_recording(self) -> None:
        with self._lock:
            if not self._recording or self._finishing:
                return
            self._finishing = True
            self._recording = False
            stream = self._stream
            self._stream = None
            timer = self._recording_timer
            self._recording_timer = None
            chunks = self._chunks
            self._chunks = []
            sample_rate = self._sample_rate
        if timer is not None and timer is not threading.current_thread():
            timer.cancel()
        if stream is not None:
            try:
                stream.stop()
            except sd.PortAudioError as exc:
                self._notify("error", f"Microphone recording stopped unexpectedly: {exc}")
                stream.close()
                return
            stream.close()
        if not chunks:
            self._notify("status", "No audio was captured.")
            return
        self._notify("status", "Transcribing offline...")
        self._executor.submit(self._transcribe, chunks, sample_rate)

    def _get_model(self) -> WhisperModel:
        with self._model_lock:
            if self._model is None:
                self._model = WhisperModel(
                    str(self.whisper_path),
                    device="cpu",
                    compute_type="int8",
                    local_files_only=True,
                )
            return self._model

    def _transcribe(self, chunks: list[np.ndarray], sample_rate: int) -> None:
        try:
            audio = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32, copy=False)
            wav_buffer = io.BytesIO()
            wavfile.write(wav_buffer, sample_rate, audio)
            wav_buffer.seek(0)
            decoded_rate, decoded_audio = wavfile.read(wav_buffer)
            audio = np.asarray(decoded_audio, dtype=np.float32)
            if decoded_rate != self.TARGET_SAMPLE_RATE:
                divisor = np.gcd(decoded_rate, self.TARGET_SAMPLE_RATE)
                audio = resample_poly(
                    audio,
                    self.TARGET_SAMPLE_RATE // divisor,
                    decoded_rate // divisor,
                ).astype(np.float32, copy=False)
            segments, _ = self._get_model().transcribe(
                audio,
                language="en",
                beam_size=1,
                vad_filter=True,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            if text:
                self._notify("transcript", text)
            else:
                self._notify("status", "No speech was recognized.")
        except Exception as exc:
            self._notify("error", f"Offline transcription failed: {exc}")

    @staticmethod
    def paste_text(text: str) -> None:
        if not text:
            return
        previous_clipboard = pyperclip.paste()
        try:
            pyperclip.copy(text)
            pyautogui.hotkey("ctrl", "v")
            time.sleep(0.15)
        finally:
            pyperclip.copy(previous_clipboard)

    @staticmethod
    def speak(text: str) -> None:
        import pyttsx3

        engine = pyttsx3.init(driverName="sapi5")
        engine.say(text)
        engine.runAndWait()

    def close(self) -> None:
        with self._lock:
            self._recording = False
            stream = self._stream
            self._stream = None
            timer = self._recording_timer
            self._recording_timer = None
        if timer is not None:
            timer.cancel()
        if stream is not None:
            try:
                stream.stop()
            except sd.PortAudioError as exc:
                self._notify("error", f"Could not stop microphone recording cleanly: {exc}")
            try:
                stream.close()
            except sd.PortAudioError as exc:
                self._notify("error", f"Could not close the microphone stream cleanly: {exc}")
        self._listener.stop()
        self._executor.shutdown(wait=False, cancel_futures=True)
