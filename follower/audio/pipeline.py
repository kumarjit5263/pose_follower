"""What happens to each block of microphone audio - shared by the live
``VoiceListener`` and the offline ``python -m follower.audio.analyze``, so a
saved recording is analysed exactly the way it was heard live.

16 kHz mono int16 samples go in (any block size); out come the privacy-safe
records of ``follower.logic.audio_file``: a loudness level every ``window``
seconds, recognised commands, and rejected speech. Each record is stamped by
``stamp()`` at the moment it is produced - the live clock, or the position in
the audio for a file.
"""
from typing import Callable, List, Optional

import numpy as np

from follower.logic import AudioRecord, command_record, level_record, rejected_record
from follower.logic.audio_file import SILENCE_DB

from .recognizer import SAMPLE_RATE, CommandRecognizer, Utterance

LEVEL_WINDOW = 0.25       # s per loudness record


class AudioPipeline:
    """``feed(samples)`` -> new records. ``utterances`` keeps every utterance
    judged so far (with its timing) for diagnostics."""

    def __init__(self, recognizer: CommandRecognizer, stamp: Callable[[], float],
                 window: float = LEVEL_WINDOW, keep_utterances: bool = False):
        self.recognizer = recognizer
        self.stamp = stamp
        self.window = window
        self.samples = 0                    # audio processed so far
        self.level_db = float(SILENCE_DB)   # latest loudness, for a meter
        self.in_speech = False
        self.utterances: Optional[List[Utterance]] = [] if keep_utterances else None
        self._per_window = max(1, int(round(window * SAMPLE_RATE)))
        self._filled, self._sumsq, self._speech = 0, 0.0, False
        self._listening = True

    @property
    def seconds(self) -> float:
        return self.samples / SAMPLE_RATE

    def feed(self, x: np.ndarray, publish: Optional[Callable] = None,
             listen: bool = True) -> List[AudioRecord]:
        """``x``: 16 kHz int16 samples. Records are passed to ``publish(make_record)``
        if given (the listener stamps and queues them atomically), else stamped
        here and returned. ``listen=False``: measure the loudness only - the audio
        isn't recognised, and an utterance in progress is dropped (used while the
        app's own announcements play)."""
        out = []
        if not listen and self._listening:
            self.recognizer.discard()
        self._listening = listen

        def emit(make):
            if publish is not None:
                publish(make)
            else:
                out.append(make(self.stamp()))

        # split at window boundaries so each level record knows if speech was heard in it
        i = 0
        while i < len(x):
            piece = x[i:i + self._per_window - self._filled]
            i += len(piece)
            utterances = self.recognizer.feed(piece.astype("<i2").tobytes()) if listen else []
            self.samples += len(piece)
            for u in utterances:
                if self.utterances is not None:
                    self.utterances.append(u)
                if u.command is not None:
                    emit(lambda t, u=u: command_record(t, u.command, u.score))
                else:
                    emit(lambda t, u=u: rejected_record(t, u.duration, u.closest, u.score))
            self._speech = self._speech or (listen and self.recognizer.in_speech)
            p = piece.astype(np.float64)
            self._sumsq += float(np.dot(p, p))
            self._filled += len(piece)
            if self._filled >= self._per_window:
                rms = (self._sumsq / self._filled) ** 0.5
                db = 20 * np.log10(rms / 32768.0) if rms > 0 else SILENCE_DB
                self.level_db, self.in_speech = max(SILENCE_DB, db), self._speech
                emit(lambda t, db=db, s=self._speech: level_record(t, db, s))
                self._filled, self._sumsq, self._speech = 0, 0.0, False
        return out

    def pause(self):
        """Audio is being skipped (microphone muted): drop any utterance in progress
        and the partly measured loudness window."""
        if self._listening or self._filled:
            self.recognizer.discard()
        self._listening = False
        self._filled, self._sumsq, self._speech = 0, 0.0, False
        self.level_db, self.in_speech = float(SILENCE_DB), False

    def finish(self, publish: Optional[Callable] = None) -> List[AudioRecord]:
        """End of the audio (files): judge an utterance still in progress."""
        out = []
        for u in self.recognizer.flush():
            if self.utterances is not None:
                self.utterances.append(u)
            make = (lambda t, u=u: command_record(t, u.command, u.score)) if u.command else \
                (lambda t, u=u: rejected_record(t, u.duration, u.closest, u.score))
            if publish is not None:
                publish(make)
            else:
                out.append(make(self.stamp()))
        return out
