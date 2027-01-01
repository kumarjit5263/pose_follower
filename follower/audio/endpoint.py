"""Speech detection ("endpointing"): finds where utterances start and end.

Pure numpy. Built to be robust to real microphones and rooms, where the
earlier detector (PocketSphinx's built-in WebRTC-style voice-activity
detector) could latch onto room noise and report "speech" for minutes on end,
so no utterance ever ended and every command was lost:

- **Speech-band energy.** Each 30 ms frame's loudness is measured over
  150-4000 Hz only, so a DC offset, mains hum (50/60 Hz and its first
  harmonic) and hiss don't count.
- **Noise floor = a low percentile of the last few seconds.** The 20th
  percentile of recent frame energies: a click or a dropout can't drag it
  far, and a command (1-2 s) fills too little of the 4 s window to raise it.
  Steady noise - at any level, even if it wanders - becomes the floor within
  seconds, so room noise can't keep the detector in "speech". Only a sound
  that keeps coming and going like speech (a conversation, a TV) does, for as
  long as it lasts; the detector is ready again as soon as it stops.
- **Sustained sound only.** Loudness is judged on the median of the last three
  frames (90 ms), so a click or a knock - one frame - never counts; speech sounds
  last longer.
- **Hysteresis.** Speech starts when several recent frames are ``start_db``
  above the floor, and continues while they stay ``end_db`` above it; it ends
  after ``hangover`` seconds below that (pauses between words are shorter).
- **Absolute minimum.** Nothing quieter than ``min_speech_db`` is speech (for
  digitally silent, e.g. muted, microphones).
"""
from collections import deque
from typing import Optional, Tuple

import numpy as np

FRAME_SECONDS = 0.03
BAND_HZ = (150.0, 4000.0)      # where speech energy is, and most room noise isn't
START_DB = 10.0                # a frame this far above the noise floor is loud
END_DB = 5.0                   # speech continues while frames stay this far above it
START_FRAMES = 3               # loud frames needed among the last START_WINDOW to start
START_WINDOW = 5
HANGOVER_SECONDS = 0.45        # quiet this long = the utterance has ended
NOISE_WINDOW_SECONDS = 4.0     # the noise floor is estimated over this much recent audio
NOISE_PERCENTILE = 20
CALIBRATION_SECONDS = 0.3      # no speech is detected before this much audio has been heard
MIN_SPEECH_DB = -75.0          # speech-band level (dBFS) below which nothing is speech


_BANDS = {}


def band_db(frame: np.ndarray, sample_rate: int, band=BAND_HZ) -> float:
    """Mean power of ``frame`` (int16 samples) within ``band``, in dBFS (a full-scale
    sine in the band is ~-3 dB)."""
    n = len(frame)
    key = (n, sample_rate, band)
    if key not in _BANDS:
        win = np.hanning(n)
        freqs = np.fft.rfftfreq(n, 1.0 / sample_rate)
        _BANDS[key] = (win, (freqs >= band[0]) & (freqs <= band[1]), n * float(np.sum(win ** 2)))
    win, sel, norm = _BANDS[key]
    spec = np.fft.rfft(np.asarray(frame, np.float64) / 32768.0 * win)
    power = 2.0 * float(np.sum(np.abs(spec[sel]) ** 2)) / norm   # Parseval, band only
    return 10.0 * np.log10(power + 1e-12)


class SpeechDetector:
    """Feed 30 ms frames in order with ``process``; it returns

    - ``("start", first_index)`` when an utterance begins (``first_index`` is the
      frame where it started, a few frames back);
    - ``("end", last_index)`` when it is over (after the hangover);
    - ``None`` otherwise.

    ``force_end()`` ends an utterance at once.
    """

    def __init__(self, sample_rate: int = 16000, start_db: float = START_DB,
                 end_db: float = END_DB, hangover: float = HANGOVER_SECONDS,
                 noise_window: float = NOISE_WINDOW_SECONDS,
                 min_speech_db: float = MIN_SPEECH_DB):
        self.sample_rate = sample_rate
        self.frame_samples = int(round(FRAME_SECONDS * sample_rate))
        self.start_db, self.end_db, self.min_speech_db = start_db, end_db, min_speech_db
        self._hangover = max(1, int(round(hangover / FRAME_SECONDS)))
        self._calibration = int(round(CALIBRATION_SECONDS / FRAME_SECONDS))
        self._energies = deque(maxlen=int(round(noise_window / FRAME_SECONDS)))
        self._last3 = deque(maxlen=3)                   # for the median (click rejection)
        self._recent = deque(maxlen=START_WINDOW)      # (index, loud?) of the last frames
        self._index = -1
        self._quiet_run = 0
        self.in_speech = False
        self.level_db = -120.0        # speech-band level of the last frame
        self.floor_db = None          # current noise-floor estimate

    def process(self, frame: np.ndarray) -> Optional[Tuple[str, int]]:
        self._index += 1
        self.level_db = band_db(frame, self.sample_rate)
        self._energies.append(self.level_db)
        self._last3.append(self.level_db)
        db = float(np.median(self._last3))
        if len(self._energies) < self._calibration:
            return None
        floor = float(np.percentile(self._energies, NOISE_PERCENTILE))
        self.floor_db = floor
        if not self.in_speech:
            loud = db >= max(floor + self.start_db, self.min_speech_db)
            self._recent.append((self._index, loud))
            if sum(flag for _, flag in self._recent) >= START_FRAMES:
                first = next(i for i, flag in self._recent if flag)
                self.in_speech, self._quiet_run = True, 0
                self._recent.clear()
                return ("start", first)
            return None
        if db >= max(floor + self.end_db, self.min_speech_db):
            self._quiet_run = 0
            return None
        self._quiet_run += 1
        if self._quiet_run >= self._hangover:
            self.in_speech = False
            return ("end", self._index)
        return None

    def force_end(self):
        self.in_speech, self._quiet_run = False, 0
        self._recent.clear()
