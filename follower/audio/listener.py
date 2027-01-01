"""Live microphone capture for voice commands, on background threads.

``VoiceListener.start()`` returns at once; loading the recognizer and opening
the microphone happen on a worker thread. From then on:

    PortAudio thread   copies each audio block (and when it arrived) into a
                       bounded queue
    worker thread      resamples to 16 kHz if needed and runs ``AudioPipeline``
                       (recognizer + loudness), which publishes privacy-safe
                       records (``follower.logic.audio_file``): a loudness level
                       every ``window`` s, recognised commands, and rejected
                       speech (no content). The audio itself is dropped once
                       processed - unless a ``tap`` is set (``--save-audio``),
                       which gets every block to save.
    main loop          ``poll(until)`` takes the records published up to a time

Nothing here ever raises into the app: if the libraries, the audio system or a
microphone are missing, or the microphone stops delivering audio, ``state``
becomes OFF and ``message`` says why; the video side carries on.

Timing: each record is stamped with the clock *and* queued under one lock, and
``poll(until)`` drains under the same lock. So when the main loop polls with a
frame's capture time, it gets exactly the records stamped at or before it -
a record stamped earlier can't still be on its way. That is what lets a replay
apply each command on the same frame as the live session did.
"""
import math
import queue
import threading
import time
from collections import deque
from enum import Enum
from typing import Callable, List, Optional

import numpy as np

from follower.logic import AudioRecord
from follower.logic.audio_file import SILENCE_DB

from .pipeline import LEVEL_WINDOW, AudioPipeline
from .recognizer import DEFAULT_MIN_SCORE, SAMPLE_RATE, CommandRecognizer, engine_name

BLOCK_SECONDS = 0.1       # s of audio per PortAudio callback
QUEUE_SECONDS = 5.0       # audio buffered if recognition falls behind (older audio is dropped)
STALL_SECONDS = 2.0       # no audio for this long = the microphone has gone away
MAX_PENDING = 20000       # published records kept until polled (~80 min of levels)


class VoiceState(Enum):
    STARTING = "starting"     # loading the recognizer / opening the microphone
    LISTENING = "listening"
    OFF = "off"               # unavailable or failed - see ``message``


class VoiceUnavailable(Exception):
    """Voice capture can't run here; the message says why (for the user)."""


_import_failure: Optional[str] = None    # why sounddevice couldn't be loaded, once known
_import_lock = threading.Lock()


def import_sounddevice():
    """The sounddevice module, or VoiceUnavailable with a helpful reason.

    The reason is remembered: after a failed import Python may hand out a half-
    loaded module next time, so the microphone and the speaker (which both call
    this, on their own threads) always report the real cause."""
    with _import_lock:
        return _import_sounddevice()


def _import_sounddevice():
    global _import_failure
    if _import_failure is not None:
        raise VoiceUnavailable(_import_failure)
    try:
        import sounddevice
    except ImportError:
        raise VoiceUnavailable("sounddevice is not installed (pip install sounddevice)") from None
    except OSError as e:   # raised at import time when the PortAudio library is missing
        _import_failure = f"{e} - on Linux install it with: sudo apt install libportaudio2"
        raise VoiceUnavailable(_import_failure) from None
    if not hasattr(sounddevice, "query_devices"):
        raise VoiceUnavailable("sounddevice failed to load (is the PortAudio library installed?)")
    return sounddevice


def parse_device(spec):
    """--mic value: an index ('2') or part of a device name ('USB'); None = default."""
    if spec is None or isinstance(spec, int):
        return spec
    spec = str(spec).strip()
    return int(spec) if spec.lstrip("-").isdigit() else spec


def list_microphones(backend=None) -> List[dict]:
    """[{'index', 'name', 'default': bool}, ...] for every input device.
    Raises VoiceUnavailable if the audio system can't be used."""
    sd = backend if backend is not None else import_sounddevice()
    try:
        devices = sd.query_devices()
        default = sd.default.device[0] if sd.default.device is not None else None
    except Exception as e:
        raise VoiceUnavailable(f"cannot list audio devices ({e})") from None
    return [{"index": i, "name": d["name"], "default": i == default}
            for i, d in enumerate(devices) if d.get("max_input_channels", 0) > 0]


def _open_params(sd, device):
    """(device, sample_rate, name) for an input device; 16 kHz if it supports it."""
    try:
        info = sd.query_devices(device, "input")
    except Exception as e:
        what = "no microphone found" if device is None else f"no microphone matching {device!r}"
        raise VoiceUnavailable(f"{what} ({e})") from None
    if not info or info.get("max_input_channels", 0) < 1:
        raise VoiceUnavailable("no microphone found")
    try:
        sd.check_input_settings(device=device, samplerate=SAMPLE_RATE, channels=1,
                                dtype="int16")
        rate = SAMPLE_RATE
    except Exception:
        rate = int(info.get("default_samplerate") or 0)
        if rate <= 0:
            raise VoiceUnavailable(f"{info.get('name', 'microphone')} reports no usable "
                                   "sample rate") from None
    return device, rate, info.get("name", "microphone")


class Resampler:
    """Streaming resampler to 16 kHz (block-by-block output equals one-shot output).

    A box filter as long as the decimation step removes most of what would
    alias, then linear interpolation - plenty for recognising speech.
    """

    def __init__(self, src_rate: int, dst_rate: int = SAMPLE_RATE):
        self.step = src_rate / dst_rate
        self.k = max(1, int(round(self.step)))
        self._fir = np.zeros(self.k - 1)    # last k-1 raw samples (filter state)
        self._buf = np.zeros(0)             # filtered samples not yet fully used
        self._pos = 0.0                     # position of the next output in _buf

    def __call__(self, x) -> np.ndarray:
        ext = np.concatenate([self._fir, np.asarray(x, float)])
        c = np.concatenate([[0.0], np.cumsum(ext)])
        filtered = (c[self.k:] - c[:-self.k]) / self.k
        self._fir = ext[len(ext) - (self.k - 1):]
        buf = np.concatenate([self._buf, filtered])
        last = len(buf) - 1
        n = int((last - self._pos) // self.step) + 1 if last >= self._pos else 0
        out = np.interp(self._pos + self.step * np.arange(n), np.arange(len(buf)), buf)
        nxt = self._pos + self.step * n
        drop = min(int(nxt), len(buf))
        self._buf, self._pos = buf[drop:], nxt - drop
        return out


class VoiceListener:
    """Listens for voice commands on the microphone in the background.

    ``device``: input device index or name fragment (None = system default).
    ``tap``: if set, called on the worker thread as ``tap(start, samples)`` for
    every block of 16 kHz int16 audio, ``start`` being the clock time of its
    first sample (used to save the audio with ``--save-audio``).
    ``backend`` / ``recognizer_factory`` / ``clock`` exist so tests can
    substitute a fake sounddevice module, recognizer and clock.
    """

    def __init__(self, device=None, min_score: float = DEFAULT_MIN_SCORE, *,
                 window: float = LEVEL_WINDOW, backend=None,
                 recognizer_factory: Optional[Callable] = None,
                 clock: Callable[[], float] = time.monotonic, tap: Optional[Callable] = None):
        self.device = parse_device(device)
        self.min_score = min_score
        self.window = window
        self._backend = backend
        self._recognizer_factory = recognizer_factory
        self._clock = clock
        self.tap = tap
        self._pipeline: Optional[AudioPipeline] = None
        self._lock = threading.Lock()
        self._records = deque(maxlen=MAX_PENDING)
        self._audio = None                 # queue.Queue of raw blocks, made once the rate is known
        self._stopping = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.state = VoiceState.STARTING
        self.message = "starting..."
        self.device_name: Optional[str] = None   # shown on screen / console only, never saved
        self.capture_rate: Optional[int] = None
        self.recognizer_name = engine_name()
        self.tap_error: Optional[str] = None     # why saving the audio stopped, if it did
        self._mutes = []                   # (start, end) clock times not to recognise
        self._private = []                 # [start, end] the user muted the microphone
        self.muted = False                 # muted by the user (thumbs up)
        self.dropped_blocks = 0            # audio lost because recognition fell behind

    # ---- public --------------------------------------------------------------------
    def start(self) -> "VoiceListener":
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="voice-listener", daemon=True)
            self._thread.start()
        return self

    @property
    def active(self) -> bool:
        return self.state is not VoiceState.OFF

    @property
    def audio_seconds(self) -> float:
        """Audio processed so far."""
        return self._pipeline.seconds if self._pipeline is not None else 0.0

    @property
    def level_db(self) -> float:
        return self._pipeline.level_db if self._pipeline is not None else float(SILENCE_DB)

    @property
    def in_speech(self) -> bool:
        return self._pipeline.in_speech if self._pipeline is not None else False

    def mute(self, start: float, end: float):
        """Don't recognise audio captured between ``start`` and ``end`` (time.monotonic()
        times) - the app's own announcement is playing then. May be called again to
        extend a window (e.g. once the real end of the playback is known)."""
        with self._lock:
            now = time.monotonic()
            self._mutes = [(s, e) for s, e in self._mutes if e > now - 10.0] + [(start, end)]

    def set_muted(self, muted: bool, at: Optional[float] = None):
        """Mute / unmute the microphone (the thumbs up), from clock time ``at`` (now
        if None). Audio captured while muted is not recognised, measured or saved -
        a ``--save-audio`` recording gets silence instead, so it stays in step."""
        at = time.monotonic() if at is None else at
        with self._lock:
            if muted and not self.muted:
                self._private.append([at, math.inf])
            elif not muted and self.muted:
                self._private[-1][1] = at
            self.muted = muted

    def _private_muted(self, start: float, end: float) -> bool:
        with self._lock:
            return any(s < end and start < e for s, e in self._private)

    def _muted(self, start: float, end: float) -> bool:
        with self._lock:
            return any(s < end and start < e for s, e in self._mutes)

    def poll(self, until: float = float("inf")) -> List[AudioRecord]:
        """Records published at or before ``until`` (clock time), oldest first.
        Their ``t`` is the clock time they were published at."""
        out = []
        with self._lock:
            while self._records and self._records[0].t <= until:
                out.append(self._records.popleft())
        return out

    def close(self, timeout: float = 2.0):
        """Stop listening (idempotent). Records not yet polled stay available."""
        self._stopping.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)
        if self.state is not VoiceState.OFF:
            self._set(VoiceState.OFF, "stopped")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ---- worker ----------------------------------------------------------------------
    def _set(self, state: VoiceState, message: str):
        with self._lock:
            if self._stopping.is_set() and state is not VoiceState.OFF:
                return                    # closing: never flip back to listening
            self.state, self.message = state, message

    def _publish(self, make_record: Callable[[float], AudioRecord]):
        with self._lock:                  # stamp + queue atomically (see module docstring)
            self._records.append(make_record(self._clock()))

    def _on_audio(self, indata, frames, time_info, status):
        """PortAudio callback: copy the block and get out (must never block)."""
        block = (time.monotonic(), bytes(indata))
        try:
            self._audio.put_nowait(block)
        except queue.Full:
            self.dropped_blocks += 1
            try:
                self._audio.get_nowait()     # drop the oldest, keep the newest
                self._audio.put_nowait(block)
            except (queue.Empty, queue.Full):
                pass

    def _run(self):
        stream = None
        try:
            stream, recognizer, rate = self._open()
            self._listen(stream, recognizer, rate)
        except VoiceUnavailable as e:
            self._set(VoiceState.OFF, str(e))
        except Exception as e:                 # never let the worker die silently
            self._set(VoiceState.OFF, f"voice capture failed ({type(e).__name__}: {e})")
        finally:
            if stream is not None:
                for method in ("abort", "close"):
                    try:
                        getattr(stream, method)()
                    except Exception:
                        pass

    def _open(self):
        sd = self._backend if self._backend is not None else import_sounddevice()
        try:
            factory = self._recognizer_factory or CommandRecognizer
            recognizer = factory(min_score=self.min_score)
        except ImportError:
            raise VoiceUnavailable("the speech recognizer is not installed "
                                   "(pip install 'pocketsphinx>=5.0.4,<5.1')") from None
        except Exception as e:
            raise VoiceUnavailable(f"the speech recognizer failed to load ({e})") from None
        device, rate, name = _open_params(sd, self.device)
        self.device_name, self.capture_rate = name, rate
        block = max(1, int(rate * BLOCK_SECONDS))
        self._audio = queue.Queue(maxsize=max(2, int(QUEUE_SECONDS / BLOCK_SECONDS)))
        try:
            stream = sd.RawInputStream(samplerate=rate, blocksize=block, device=device,
                                       channels=1, dtype="int16", callback=self._on_audio)
            stream.start()
        except Exception as e:
            raise VoiceUnavailable(f"cannot open {name} ({e})") from None
        return stream, recognizer, rate

    def _listen(self, stream, recognizer, rate):
        if self._stopping.is_set():
            return
        self._set(VoiceState.LISTENING, f"listening on {self.device_name}")
        resample = Resampler(rate) if rate != SAMPLE_RATE else None
        pipeline = self._pipeline = AudioPipeline(recognizer, self._clock, self.window)
        last_audio = time.monotonic()     # real time, whatever clock stamps the records
        while not self._stopping.is_set():
            try:
                arrived, block = self._audio.get(timeout=0.25)
            except queue.Empty:
                if not getattr(stream, "active", True) or \
                        time.monotonic() - last_audio > STALL_SECONDS:
                    self._set(VoiceState.OFF, "the microphone stopped delivering audio")
                    return
                continue
            last_audio = time.monotonic()
            x = np.frombuffer(block, "<i2")
            started = arrived - len(x) / rate          # clock time of the block's first sample
            if resample is not None:
                x = np.clip(np.round(resample(x)), -32768, 32767).astype("<i2")
            ended = started + len(x) / SAMPLE_RATE
            private = self._private_muted(started, ended)      # muted by the user
            tap = self.tap
            if tap is not None:
                try:
                    tap(started, np.zeros_like(x) if private else x)
                except Exception as e:             # saving must never stop recognition
                    self.tap = None
                    self.tap_error = f"{type(e).__name__}: {e}"
            if private:
                pipeline.pause()                   # nothing heard, nothing measured
                continue
            muted = self._muted(started, ended)    # the app's own announcement
            pipeline.feed(x, publish=self._publish, listen=not muted)
