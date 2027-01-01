"""Voice input for the main loop - the live microphone or a recorded
``.audio.jsonl`` - behind one interface:

    poll(frame_t)  the audio records up to this frame, on the session clock
                   (commands among them are applied on this frame)
    rest()         the records after the last frame, at the end of a session
    plus what the on-screen microphone indicator shows (``label``, ``active``,
    ``level_db``, ``speech``, ``note``).

The records are privacy-safe metadata (``follower.logic.audio_file``); no
audio reaches this module.
"""
import math
from typing import List, Optional

from follower.logic import AudioFile, AudioRecord, RecordedVoice
from follower.logic.audio_file import COMMAND, LEVEL, REJECTED, SILENCE_DB

NOTE_SECONDS = 1.5     # how long "not a command" stays on screen


class _Feed:
    label = "MIC"
    saved_as = "voice"

    def __init__(self):
        self.level_db = float(SILENCE_DB)
        self.speech = False
        self._note, self._note_until = "", -math.inf

    @property
    def active(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return ""

    def note(self, t: float) -> str:
        return self._note if t < self._note_until else ""

    def _observe(self, records: List[AudioRecord], t: float):
        for r in records:
            if r.type == LEVEL:
                self.level_db, self.speech = float(r.db), bool(r.speech)
            elif r.type == REJECTED:
                self._note, self._note_until = "not a command", t + NOTE_SECONDS
            elif r.type == COMMAND:
                self._note_until = -math.inf


class RecordedVoiceFeed(_Feed):
    """Replays an ``.audio.jsonl`` with the live timing rule (``RecordedVoice``)."""

    label = "MIC (recorded)"

    def __init__(self, audio: AudioFile):
        super().__init__()
        self.file = audio
        self._voice = RecordedVoice(audio.records())

    @property
    def description(self) -> str:
        return f"recorded ({self.file.path.name})"

    def poll(self, t: float) -> List[AudioRecord]:
        records = self._voice.poll(t)
        self._observe(records, t)
        return records

    def rest(self) -> List[AudioRecord]:
        return self._voice.remaining()


class LiveVoice(_Feed):
    """Feeds a ``VoiceListener``'s records into the loop of a live ``FrameSource``.

    The listener stamps records with ``time.monotonic()``; the source stamps
    each frame the same way (``frame_clock``) and counts session time from its
    first frame (``t0``). Polling with the frame's own clock reading returns
    exactly the records published before that frame was captured, and
    converting with the same ``t0`` keeps them ``<=`` the frame's session time -
    so a replay (``RecordedVoiceFeed``) puts every command on the same frame.
    Records from before the first frame are dropped (the session hadn't started).
    """

    def __init__(self, listener, source):
        super().__init__()
        self.listener = listener
        self.source = source
        self._prev_t: Optional[float] = None
        self._reported = None

    @property
    def active(self) -> bool:
        return self.listener.active

    @property
    def status(self) -> str:
        return self.listener.message

    @property
    def description(self) -> str:
        """For saved files: deliberately without the device name (it can name a person)."""
        return {"listening": "microphone", "starting": "microphone"}.get(
            self.listener.state.value, "off (no voice capture)")

    def set_muted(self, muted: bool):
        """Follow the mute state (thumbs up) from the frame just captured on."""
        if muted != self.listener.muted:
            self.listener.set_muted(muted, self.source.frame_clock)

    def status_change(self) -> Optional[str]:
        """The listener's status message if it changed since the last call (for the console)."""
        current = (self.listener.state, self.listener.message)
        if current == self._reported:
            return None
        self._reported = current
        state, message = current
        return f"off - {message}" if state.value == "off" else message

    def _convert(self, records, upper: Optional[float]) -> List[AudioRecord]:
        t0 = self.source.t0
        out = []
        for r in records:
            if t0 is None or r.t < t0:
                continue
            t = r.t - t0
            if self._prev_t is not None and t <= self._prev_t:
                # published after the previous frame: keep it strictly after that frame's
                # time even if rounding made them equal, so replays match exactly
                t = math.nextafter(self._prev_t, math.inf)
            if upper is not None:
                t = min(t, upper)
            out.append(r.with_t(t))
        return out

    def poll(self, t: float) -> List[AudioRecord]:
        clock = self.source.frame_clock
        if clock is None:
            return []
        records = self._convert(self.listener.poll(clock), upper=t)
        self._prev_t = t
        self._observe(records, t)
        return records

    def rest(self) -> List[AudioRecord]:
        return self._convert(self.listener.poll(), upper=None)
