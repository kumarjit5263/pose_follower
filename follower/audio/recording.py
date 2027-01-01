"""Saving the microphone audio of a session (``--record NAME --save-audio``),
for debugging voice recognition.

THIS IS RAW AUDIO - it contains the voices of everyone in the room. It is
only ever written when asked for explicitly; normal sessions keep just the
privacy-safe ``.audio.jsonl`` metadata.

What is saved is what the recognizer heard: 16 kHz mono, after resampling.
Sample 0 is session time 0 - the capture time of the first video frame - so
the file lines up with ``<name>.mp4``, ``<name>.landmarks.jsonl`` and
``<name>.audio.jsonl`` (to within one audio block, ~0.1 s). Audio from before
the first frame is dropped; if the microphone started after it, the start is
padded with silence.

Formats: MP3 (small, lossy - fine for listening and for re-analysis), FLAC
(lossless) or WAV. MP3 and FLAC need the ``soundfile`` package (libsndfile
>= 1.1 for MP3); without it - or if its library can't write MP3 - the audio
is saved as WAV with Python's own ``wave`` module instead, so saving never
fails for lack of an encoder.
"""
import threading
import wave
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .recognizer import SAMPLE_RATE

FORMATS = ("mp3", "flac", "wav")
PENDING_SECONDS = 30.0        # audio kept while waiting for the first video frame


def _soundfile_writer(path: Path, fmt: str):
    """A soundfile.SoundFile open for writing ``fmt``, or None if that isn't possible."""
    try:
        import soundfile as sf
    except (ImportError, OSError):
        return None
    spec = {"mp3": ("MP3", "MPEG_LAYER_III"), "flac": ("FLAC", "PCM_16"),
            "wav": ("WAV", "PCM_16")}[fmt]
    try:
        if spec[0] not in sf.available_formats():
            return None
        return sf.SoundFile(str(path), "w", SAMPLE_RATE, 1, format=spec[0], subtype=spec[1])
    except Exception:
        return None


class _WaveWriter:
    """Standard-library WAV writer with the same ``write`` / ``close`` as SoundFile."""

    def __init__(self, path: Path):
        self._w = wave.open(str(path), "wb")
        self._w.setnchannels(1)
        self._w.setsampwidth(2)
        self._w.setframerate(SAMPLE_RATE)

    def write(self, x: np.ndarray):
        self._w.writeframes(np.asarray(x, "<i2").tobytes())

    def close(self):
        self._w.close()


class AudioRecorder:
    """Writes 16 kHz int16 blocks, each with the clock time of its first sample,
    to ``folder/name.<fmt>`` starting at session time 0 (``session_start()``,
    which returns None until the first video frame).

    Thread-safe: blocks arrive on the listener's thread while the main thread
    may close it; blocks after ``close`` are ignored.
    """

    def __init__(self, folder, name: str, fmt: str = "mp3",
                 session_start: Callable[[], Optional[float]] = lambda: None):
        if fmt not in FORMATS:
            raise ValueError(f"unknown audio format {fmt!r} (use one of {', '.join(FORMATS)})")
        self.requested = fmt
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self._writer = _soundfile_writer(folder / f"{name}.{fmt}", fmt)
        if self._writer is None:
            fmt = "wav"
            self._writer = _WaveWriter(folder / f"{name}.wav")
        self.format = fmt
        self.path = folder / f"{name}.{fmt}"
        self._session_start = session_start
        self._lock = threading.Lock()
        self._pending = []               # (start, samples) before the first frame
        self._pending_samples = 0
        self._started = False            # sample 0 has been written
        self.samples = 0                 # written so far
        self.closed = False

    @property
    def fell_back(self) -> bool:
        """True if the requested format couldn't be written and WAV was used instead."""
        return self.format != self.requested

    @property
    def seconds(self) -> float:
        return self.samples / SAMPLE_RATE

    def write_block(self, start: float, x: np.ndarray):
        """``start``: clock time (time.monotonic()) of the block's first sample."""
        with self._lock:
            if self.closed:
                return
            if self._started:
                self._write(x)
                return
            self._pending.append((start, np.asarray(x, "<i2")))
            self._pending_samples += len(x)
            t0 = self._session_start()
            if t0 is None:
                while self._pending_samples > PENDING_SECONDS * SAMPLE_RATE:   # bounded
                    self._pending_samples -= len(self._pending.pop(0)[1])
                return
            self._begin(t0)

    def _begin(self, t0: float):
        """Write the pending audio from session time 0 on."""
        first_start = self._pending[0][0]
        audio = np.concatenate([x for _, x in self._pending])
        self._pending, self._pending_samples = [], 0
        offset = int(round((t0 - first_start) * SAMPLE_RATE))   # samples before t0
        if offset >= 0:
            audio = audio[offset:]
        else:                                                   # started after t0
            audio = np.concatenate([np.zeros(-offset, "<i2"), audio])
        self._started = True
        self._write(audio)

    def _write(self, x: np.ndarray):
        if len(x):
            self._writer.write(np.asarray(x, "<i2"))
            self.samples += len(x)

    def close(self) -> Optional[Path]:
        """Finish the file. Returns its path, or None if nothing was recorded
        (no audio arrived after the first frame) - then no file is left behind."""
        with self._lock:
            if self.closed:
                return self.path if self.samples else None
            self.closed = True
            if not self._started and self._pending:
                t0 = self._session_start()
                if t0 is not None:
                    self._begin(t0)
            self._writer.close()
        if not self.samples:
            self.path.unlink(missing_ok=True)
            return None
        return self.path
