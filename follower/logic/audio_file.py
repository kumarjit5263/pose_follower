"""Read / write audio metadata recordings (``*.audio.jsonl``) - the audio
counterpart of ``*.landmarks.jsonl``.

Like the landmark file holds MediaPipe's output instead of video, this holds
what the voice pipeline *concluded* instead of sound. It contains no audio
samples, no spectra or other voice features, no transcript, and no device name
- nothing that could identify a speaker or reveal what was said, beyond the
fixed command vocabulary:

Format (JSON Lines):
  line 1  header: {"format": "pose_follower.audio", "version": 1, "source",
                   "kind", "window", "commands", "recognizer", "min_score", ...}
  line 2+ one record each, in time order; ``t`` is seconds on the session
          clock (the same clock as the landmark file's frames):
    {"type": "level", "t", "db", "speech"}
        loudness of the last ``window`` seconds in whole dBFS (-90 = silence)
        and whether any speech was detected in it
    {"type": "command", "t", "command", "score"}
        a recognised command (e.g. "stop_following") and its confidence
    {"type": "rejected", "t", "duration", "closest", "score"}
        speech that was not accepted as a command: how long it lasted, the
        command it was closest to (or null) and its confidence

Replaying: a command applies on the first frame with ``frame.t >= t`` (see
``follower.logic.voice``), so replaying the landmark file together with this
file reproduces the live session exactly.
"""
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional

from .scenarios import scenario_stem
from .voice import COMMAND_PHRASES, VoiceCommand

FORMAT = "pose_follower.audio"
VERSION = 1
SUFFIX = ".audio.jsonl"
SILENCE_DB = -90                 # floor for the level (digital silence)
CONTENTS = ("loudness per window (whole dB), speech detected yes/no, and recognised "
            "commands from the fixed vocabulary only - no audio, voice features, "
            "transcripts or device names")

LEVEL, COMMAND, REJECTED = "level", "command", "rejected"


@dataclass(frozen=True)
class AudioRecord:
    """One line of an audio file. Which fields are used depends on ``type``."""
    type: str                              # LEVEL / COMMAND / REJECTED
    t: float
    db: Optional[int] = None               # LEVEL
    speech: Optional[bool] = None          # LEVEL
    command: Optional[VoiceCommand] = None  # COMMAND (REJECTED: the closest one, if any)
    score: Optional[float] = None          # COMMAND / REJECTED
    duration: Optional[float] = None       # REJECTED

    def with_t(self, t: float) -> "AudioRecord":
        return AudioRecord(self.type, t, self.db, self.speech, self.command, self.score,
                           self.duration)


def level_record(t: float, db: float, speech: bool) -> AudioRecord:
    return AudioRecord(LEVEL, t, db=int(max(SILENCE_DB, min(0, round(db)))), speech=bool(speech))


def command_record(t: float, command: VoiceCommand, score: float) -> AudioRecord:
    return AudioRecord(COMMAND, t, command=command, score=round(float(score), 2))


def rejected_record(t: float, duration: float, closest: Optional[VoiceCommand] = None,
                    score: Optional[float] = None) -> AudioRecord:
    return AudioRecord(REJECTED, t, duration=round(float(duration), 2), command=closest,
                       score=None if score is None else round(float(score), 2))


def _to_json(r: AudioRecord) -> dict:
    """Only whitelisted, typed fields are written - never free text."""
    if r.type == LEVEL:
        return {"type": LEVEL, "t": float(r.t), "db": int(r.db), "speech": bool(r.speech)}
    if r.type == COMMAND:
        if not isinstance(r.command, VoiceCommand):
            raise TypeError("a command record needs a VoiceCommand")
        return {"type": COMMAND, "t": float(r.t), "command": r.command.key,
                "score": round(float(r.score), 2)}
    if r.type == REJECTED:
        if r.command is not None and not isinstance(r.command, VoiceCommand):
            raise TypeError("'closest' must be a VoiceCommand or None")
        return {"type": REJECTED, "t": float(r.t), "duration": round(float(r.duration), 2),
                "closest": r.command.key if r.command else None,
                "score": None if r.score is None else round(float(r.score), 2)}
    raise ValueError(f"unknown audio record type {r.type!r}")


def _from_json(d: dict) -> AudioRecord:
    kind, t = d["type"], float(d["t"])
    if kind == LEVEL:
        return AudioRecord(LEVEL, t, db=int(d["db"]), speech=bool(d["speech"]))
    if kind == COMMAND:
        return AudioRecord(COMMAND, t, command=VoiceCommand.from_key(d["command"]),
                           score=float(d["score"]))
    if kind == REJECTED:
        closest = d.get("closest")
        score = d.get("score")
        return AudioRecord(REJECTED, t, duration=float(d["duration"]),
                           command=VoiceCommand.from_key(closest) if closest else None,
                           score=None if score is None else float(score))
    raise ValueError(f"unknown record type {kind!r}")


class AudioFileWriter:
    """Streams records to a ``.audio.jsonl`` file.

    ``header`` values are written as given, so pass only non-identifying
    information (e.g. ``kind="microphone"``, never the device's name).
    ``update_header`` replaces header values; the header line is rewritten on
    ``close`` (useful for things only known once capture has started).
    """

    def __init__(self, path, *, source: str, kind: str, window: float, **extra):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w", encoding="utf-8")
        self.header = {"format": FORMAT, "version": VERSION, "source": source, "kind": kind,
                       "window": float(window), "commands": list(COMMAND_PHRASES),
                       "contains": CONTENTS, **extra}
        self._f.write(json.dumps(self.header) + "\n")
        self._header_dirty = False
        self.records = 0
        self._last_t = None

    def update_header(self, **values):
        self.header = {**self.header, **values}
        self._header_dirty = True

    def write(self, record: AudioRecord):
        if self._last_t is not None and record.t < self._last_t:
            raise ValueError(f"audio records must be in time order ({record.t} < {self._last_t})")
        self._f.write(json.dumps(_to_json(record), separators=(",", ":")) + "\n")
        self.records += 1
        self._last_t = record.t

    def write_all(self, records):
        for r in records:
            self.write(r)

    def close(self):
        if self._f.closed:
            return
        self._f.close()
        if self._header_dirty:
            lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
            lines[0] = json.dumps(self.header) + "\n"
            self.path.write_text("".join(lines), encoding="utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class AudioFile:
    """An audio metadata recording opened for reading."""

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open(encoding="utf-8") as f:
            first = f.readline()
        try:
            header = json.loads(first)
        except json.JSONDecodeError:
            header = None
        if not isinstance(header, dict) or header.get("format") != FORMAT:
            raise ValueError(f"{self.path} is not a pose_follower audio file")
        if header.get("version") != VERSION:
            raise ValueError(f"{self.path}: unsupported version {header.get('version')}")
        self.header = header

    def records(self) -> Iterator[AudioRecord]:
        with self.path.open(encoding="utf-8") as f:
            f.readline()  # header
            for n, line in enumerate(f, start=2):
                if not line.strip():
                    continue
                try:
                    yield _from_json(json.loads(line))
                except (KeyError, TypeError, ValueError) as e:
                    raise ValueError(f"{self.path}:{n}: bad audio record ({e})") from e

    def commands(self) -> List[AudioRecord]:
        return [r for r in self.records() if r.type == COMMAND]


def is_audio_file(path) -> bool:
    return Path(path).name.lower().endswith(SUFFIX)


def audio_path_for(path) -> Path:
    """The audio file that belongs with a recording: 'x/walk.landmarks.jsonl' or
    'x/walk.mp4' -> 'x/walk.audio.jsonl'."""
    p = Path(path)
    return p.with_name(scenario_stem(p) + SUFFIX)
