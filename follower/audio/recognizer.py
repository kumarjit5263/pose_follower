"""Offline recognition of the four voice commands with PocketSphinx.

Audio (16 kHz mono int16) is fed in chunks of any size. A speech detector
(``endpoint.py``) cuts it into utterances; each utterance is decoded against a
grammar that contains only the command phrases, so free speech is never
transcribed - not even in memory. Because such a grammar forces *any* speech
onto its closest command, each result is scored and rejected below a
threshold:

    score = the lowest, over the phrase's words, of the word's acoustic
            log-likelihood per 10 ms frame, relative to the best-scoring
            sound at each frame (PocketSphinx normalises scores that way).

A command scores about -1.5 to -2.5 in synthetic speech, and -2.3 to -3.2 in
a recorded live session with a real voice (tests/scenarios/voice_check); speech
that merely resembles one (e.g. "I am following the recipe") scores lower.
Benchmark of the whole pipeline on synthetic speech (espeak-ng; 10 voices x 4 commands,
40 non-command sentences x 4 voices, light noise):

    threshold  commands accepted (US-English voices)  non-commands accepted
      -2.5         46% (70%)                             2.5%
      -3.0         68% (85%)                             4.4%
      -3.5         84% (100%)  <- default                5.9%
      -4.0         90% (100%)                            9.1%
      -4.5         92% (100%)                           16.2%

At the default, every false alarm sounded nearly like a command ("stopped
following", "showing skeleton", "show me the skeleton key"); none of the
sentences without a command word fired. Near-misses like "starting to follow"
score close to the threshold (about -3 to -4.5, depending on how the
utterance is cut), so they can occasionally pass.

Soft first sounds ("s" of "stop", "sh" of "show") are quieter than the
detector's start threshold, so the 0.3 s before each utterance is decoded
too. Each utterance is decoded in one go once it has ended (~20 ms), so its
loudness is normalised over the whole utterance - more accurate than frame by
frame. Speech longer than 5 s is conversation, not a command: it is dropped,
and ignored until it ends.

Before decoding, a little noise (``DITHER``, far below any room's noise) is
added. Stretches of exact digital silence - from microphones with noise
suppression, or synthesised speech - have a log-energy of minus infinity,
which wrecks the decoder's normalisation: such utterances weren't recognised
at all. (Deterministic: the same audio always gives the same result.)
"""
import math
from collections import deque
from dataclasses import dataclass
from importlib import metadata
from typing import List, Optional

import numpy as np

from follower.logic import COMMAND_PHRASES, VoiceCommand

from .endpoint import SpeechDetector

SAMPLE_RATE = 16000            # what the acoustic model expects
DEFAULT_MIN_SCORE = -3.5       # acceptance threshold (see module docstring)
PREROLL_SECONDS = 0.3          # audio before the detected start that is decoded too
MAX_UTTERANCE_SECONDS = 5.0    # longer speech is conversation, not a command
DITHER = 8.0                   # RMS (int16 units, ~-72 dBFS) of noise added before decoding
_NOT_WORDS = {"<s>", "</s>", "<sil>", "[NOISE]", "NULL"}


@dataclass(frozen=True)
class Utterance:
    """One stretch of speech, as judged by the recognizer."""
    duration: float                       # seconds
    command: Optional[VoiceCommand]       # the accepted command, or None
    closest: Optional[VoiceCommand]       # best-matching command, accepted or not (None: no match)
    score: Optional[float]                # confidence of ``closest`` (higher is better)
    start: float = 0.0                    # s from the start of the audio (incl. the pre-roll)


def _dither(audio: bytes) -> bytes:
    """``audio`` (int16) plus a little fixed noise - see ``DITHER``."""
    x = np.frombuffer(audio, "<i2").astype(np.float64)
    x += np.random.default_rng(len(x)).normal(0.0, DITHER, len(x))
    return np.clip(np.round(x), -32768, 32767).astype("<i2").tobytes()


def grammar() -> str:
    """JSGF grammar allowing exactly the command phrases."""
    return ("#JSGF V1.0;\ngrammar commands;\n"
            f"public <command> = {' | '.join(COMMAND_PHRASES)};\n")


def engine_name() -> str:
    try:
        return f"pocketsphinx {metadata.version('pocketsphinx')}, en-us, command grammar"
    except metadata.PackageNotFoundError:
        return "pocketsphinx, en-us, command grammar"


class CommandRecognizer:
    """Streaming command recognizer. ``feed(pcm)`` returns the utterances that
    ended within that audio; ``in_speech`` tells whether speech is going on.

    Raises ImportError if PocketSphinx isn't installed.
    """

    sample_rate = SAMPLE_RATE

    def __init__(self, min_score: float = DEFAULT_MIN_SCORE, preroll: float = PREROLL_SECONDS,
                 max_utterance: float = MAX_UTTERANCE_SECONDS, detector=None):
        from pocketsphinx import Decoder   # noqa: deferred, optional dependency
        self.min_score = min_score
        self.detector = detector or SpeechDetector(SAMPLE_RATE)
        self._dec = Decoder(lm=None, samprate=SAMPLE_RATE, loglevel="FATAL")
        self._dec.add_jsgf_string("commands", grammar())
        self._dec.activate_search("commands")
        self._frame_samples = self.detector.frame_samples
        self._frame_bytes = 2 * self._frame_samples
        self._frame_len = self._frame_samples / SAMPLE_RATE
        self._preroll = int(round(preroll / self._frame_len))
        self._max_frames = int(max_utterance / self._frame_len)
        # recent raw frames by index, for the pre-roll (and the detector's look-back)
        self._history = deque(maxlen=self._preroll + 16)
        self._buf = bytearray()
        self._index = 0              # index of the next frame
        self._in_utt = False         # an utterance is in progress
        self._utt = bytearray()      # its audio so far (pre-roll + speech), decoded at the end
        self._utt_frames = 0
        self._utt_start = 0              # index of the utterance's first frame
        self._skipping = False           # ignoring the rest of over-long speech

    @property
    def in_speech(self) -> bool:
        return self._in_utt or self._skipping

    def feed(self, pcm: bytes) -> List[Utterance]:
        """``pcm``: 16 kHz mono signed 16-bit little-endian samples, any length."""
        self._buf += pcm
        out = []
        fb = self._frame_bytes
        while len(self._buf) >= fb:
            frame = bytes(self._buf[:fb])
            del self._buf[:fb]
            done = self._process(frame)
            if done is not None:
                out.append(done)
        return out

    def discard(self):
        """Forget any utterance in progress and the recent audio (e.g. the app's
        own announcement is about to be played - it isn't a command)."""
        self._in_utt, self._utt, self._utt_frames = False, bytearray(), 0
        self._skipping = False
        self._history.clear()
        self._buf.clear()
        self.detector.force_end()

    def flush(self) -> List[Utterance]:
        """End of the audio: finish an utterance still in progress."""
        out = [self._finish(too_long=False)] if self._in_utt else []
        self._buf.clear()
        self._skipping = False
        return out

    # ---- internals ------------------------------------------------------------------
    def _process(self, frame: bytes) -> Optional[Utterance]:
        index = self._index
        self._index += 1
        self._history.append((index, frame))
        event = self.detector.process(np.frombuffer(frame, "<i2"))
        if self._skipping:
            if event is not None and event[0] == "end":
                self._skipping = False
            return None
        if event is not None and event[0] == "start":
            first = event[1]
            self._in_utt, self._utt, self._utt_frames = True, bytearray(), 0
            self._utt_start = None
            for i, f in self._history:                 # pre-roll + the frames since the start
                if first - self._preroll <= i <= index:
                    self._utt_start = i if self._utt_start is None else self._utt_start
                    self._add(f)
            return None
        if not self._in_utt:
            return None
        self._add(frame)
        if event is not None and event[0] == "end":
            return self._finish(too_long=False)
        if self._utt_frames >= self._max_frames:
            # conversation (or a long noise), not a command: drop it and ignore the
            # rest of it - the detector ends it within seconds, however loud the room
            self._skipping = True
            return self._finish(too_long=True)
        return None

    def _add(self, frame: bytes):
        self._utt += frame
        self._utt_frames += 1

    def _finish(self, too_long: bool) -> Utterance:
        self._in_utt = False
        duration = round(self._utt_frames * self._frame_len, 3)
        start = round((self._utt_start or 0) * self._frame_len, 3)
        audio, self._utt = bytes(self._utt), bytearray()   # the audio goes no further
        if too_long:
            return Utterance(duration, None, None, None, start)
        self._dec.start_utt()
        self._dec.process_raw(_dither(audio), False, True)  # whole utterance at once
        self._dec.end_utt()
        hyp = self._dec.hyp()
        closest = VoiceCommand.from_phrase(hyp.hypstr) if hyp is not None and hyp.hypstr else None
        if closest is None:
            return Utterance(duration, None, None, None, start)
        score = self._score()
        return Utterance(duration, closest if score >= self.min_score else None, closest, score,
                         start)

    def _score(self) -> float:
        """Lowest per-frame acoustic log-likelihood over the hypothesis' words."""
        worst = 0.0
        for seg in self._dec.seg() or ():
            if seg.word in _NOT_WORDS:
                continue
            frames = max(seg.end_frame - seg.start_frame + 1, 1)
            worst = min(worst, math.log(max(seg.ascore, 1e-300)) / frames)
        return worst
