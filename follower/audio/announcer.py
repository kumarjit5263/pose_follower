"""Spoken announcements ("Tracking stopped", "Skeleton shown", ...), played on
a background thread so the video never waits for them.

Speech engines, tried in order - both with an American English female voice:

- ``say`` - macOS's built-in speech (natural voices, nothing to install), with
  the first installed of ``SAY_VOICES`` (Samantha ships with macOS);
- ``espeak`` - espeak-ng (bundled in the ``espeakng-loader`` wheel), voice
  ``ESPEAK_VOICE``, played through PortAudio (``sounddevice``) on the default
  output device.

Like the listener, nothing here ever raises into the app: if no engine or no
speaker is available, ``state`` becomes OFF and ``message`` says why.

``on_play(start, end)`` is called when an announcement starts playing (with
its expected end) and again when it has finished (with the real end), in
``time.monotonic()`` times - the app uses it to make the listener ignore the
microphone meanwhile, so the app never hears itself.
"""
import math
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from enum import Enum
from typing import Callable, List, Optional, Sequence

import numpy as np

ENGINES = ("say", "espeak")
# American English, female. espeak-ng: US English with the "female2" variant (pitch
# ~210 Hz, typical of an adult woman; the default voice is male, ~110 Hz).
ESPEAK_VOICE = "en-us+f2"
# macOS voices for American English, female - the first one installed is used.
# Samantha ships with macOS; the others can be added in System Settings.
SAY_VOICES = ("Samantha", "Allison", "Ava", "Susan", "Zoe", "Nicky", "Joelle", "Kathy")
QUEUE_SIZE = 4            # announcements waiting; older ones are dropped when it's full
SAY_TIMEOUT = 15.0        # s - a `say` that takes longer is given up on


class AnnouncerState(Enum):
    STARTING = "starting"
    READY = "ready"
    OFF = "off"


def _default_engines() -> List[str]:
    return ["say", "espeak"] if sys.platform == "darwin" else ["espeak"]


def installed_say_voices(path: str) -> dict:
    """{voice name: language} from ``say -v ?`` (lines like
    'Samantha            en_US    # Hello! My name is Samantha.')."""
    try:
        out = subprocess.run([path, "-v", "?"], capture_output=True, text=True, timeout=10,
                             stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    voices = {}
    for line in out.splitlines():
        m = re.match(r"^(.+?)\s+([a-z]{2,3}[_-][A-Za-z0-9]+)\s+#", line)
        if m:
            voices[m.group(1).strip()] = m.group(2)
    return voices


class _Say:
    """macOS ``say``: blocks until it has finished speaking."""

    def __init__(self, command: str = "say"):
        path = shutil.which(command)
        if path is None:
            raise RuntimeError(f"'{command}' command not found")
        self.path = path
        installed = installed_say_voices(path)
        self.voice = next((v for v in SAY_VOICES if v in installed), None)
        self.name = f"macOS speech ('say', voice {self.voice})" if self.voice else \
            "macOS speech ('say', system voice - no American female voice installed)"

    def play(self, text: str, on_play: Callable):
        start = time.monotonic()
        on_play(start, start + 0.4 + 0.09 * len(text))          # rough guess, fixed below
        voice = ["-v", self.voice] if self.voice else []
        subprocess.run([self.path, *voice, text], timeout=SAY_TIMEOUT, check=True,
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
        on_play(start, time.monotonic())


class _Espeak:
    """espeak-ng synthesis, played on the default output device."""

    def __init__(self, backend=None, synthesize=None):
        if synthesize is None:
            from .tts import synthesize as espeak
            espeak("")                        # loads the engine now: ImportError / OSError
            synthesize = espeak
        if backend is None:
            from .listener import import_sounddevice
            backend = import_sounddevice()    # VoiceUnavailable if PortAudio is missing
        self.sd, self.synthesize = backend, synthesize
        info = backend.query_devices(None, "output")   # raises if there is no output device
        self.name = f"espeak-ng ({ESPEAK_VOICE}) on {info.get('name', 'the speakers')}"
        self.default_rate = int(info.get("default_samplerate") or 0)

    def _rate(self, rate: int) -> int:
        try:
            self.sd.check_output_settings(samplerate=rate, channels=1, dtype="int16")
            return rate
        except Exception:
            if self.default_rate <= 0:
                raise
            return self.default_rate

    def play(self, text: str, on_play: Callable):
        x, rate = self.synthesize(text, voice=ESPEAK_VOICE)
        out_rate = self._rate(rate)
        if out_rate != rate:                  # linear interpolation is fine for a voice
            n = int(round(len(x) * out_rate / rate))
            x = np.interp(np.arange(n) * rate / out_rate, np.arange(len(x)), x)
            x = np.clip(np.round(x), -32768, 32767).astype(np.int16)
        with self.sd.OutputStream(samplerate=out_rate, channels=1, dtype="int16") as stream:
            latency = float(getattr(stream, "latency", 0.0) or 0.0)
            start = time.monotonic()
            on_play(start, start + len(x) / out_rate + latency)
            stream.write(x.reshape(-1, 1))
            time.sleep(latency)               # let the tail play out
        on_play(start, time.monotonic())


class Announcer:
    """``say(text)`` queues an announcement and returns at once.

    ``engines``: names from ``ENGINES`` to try, in order (default: ``say`` on
    macOS, then ``espeak``). ``backend`` / ``synthesize`` / ``say_command``
    exist so tests can substitute a fake sounddevice, synthesiser and command.
    """

    def __init__(self, engines: Optional[Sequence[str]] = None,
                 on_play: Optional[Callable[[float, float], None]] = None, *,
                 backend=None, synthesize=None, say_command: str = "say"):
        self.engines = list(engines) if engines is not None else _default_engines()
        self.on_play = on_play or (lambda start, end: None)
        self._backend, self._synthesize, self._say_command = backend, synthesize, say_command
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=QUEUE_SIZE)
        self._thread: Optional[threading.Thread] = None
        self._closing = threading.Event()
        self.state = AnnouncerState.STARTING
        self.message = "starting..."
        self.spoken: List[str] = []         # announcements played so far
        self.dropped = 0                    # announcements skipped (queue full)
        self._reported = None

    # ---- public --------------------------------------------------------------------
    def start(self) -> "Announcer":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="announcer", daemon=True)
            self._thread.start()
        return self

    @property
    def active(self) -> bool:
        return self.state is not AnnouncerState.OFF

    def say(self, text: str):
        if not self.active or self._closing.is_set():
            return
        while True:
            try:
                self._queue.put_nowait(text)
                return
            except queue.Full:              # keep the newest: drop the oldest waiting
                try:
                    self._queue.get_nowait()
                    self.dropped += 1
                except queue.Empty:
                    pass

    def status_change(self) -> Optional[str]:
        """Status message if it changed since the last call (for the console)."""
        current = (self.state, self.message)
        if current == self._reported or self.state is AnnouncerState.STARTING:
            return None
        self._reported = current
        return self.message if self.active else f"off - {self.message}"

    def close(self, timeout: float = 3.0):
        """Stop after the announcement that is playing (idempotent)."""
        self._closing.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ---- worker ----------------------------------------------------------------------
    def _open(self):
        reasons = []
        for name in self.engines:
            try:
                if name == "say":
                    return _Say(self._say_command)
                if name == "espeak":
                    return _Espeak(self._backend, self._synthesize)
                reasons.append(f"{name}: unknown engine")
            except Exception as e:           # ImportError, OSError, VoiceUnavailable, ...
                reasons.append(f"{name}: {e}")
        raise RuntimeError("; ".join(reasons) or "no speech engine configured")

    def _run(self):
        try:
            engine = self._open()
        except Exception as e:
            self.state, self.message = AnnouncerState.OFF, f"no speech output ({e})"
            return
        self.state, self.message = AnnouncerState.READY, f"speaking with {engine.name}"
        while True:
            try:
                text = self._queue.get(timeout=0.2)
            except queue.Empty:
                if self._closing.is_set():
                    return                    # closing and nothing left to say
                continue
            if text is None:
                return
            try:
                engine.play(text, self._notify)
                self.spoken.append(text)
            except Exception as e:
                self.state = AnnouncerState.OFF
                self.message = f"speech output failed ({type(e).__name__}: {e})"
                return

    def _notify(self, start: float, end: float):
        try:
            self.on_play(start, end if math.isfinite(end) else start + 5.0)
        except Exception:
            pass                              # muting the microphone is best-effort
