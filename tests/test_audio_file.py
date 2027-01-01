"""follower.logic.audio_file - the .audio.jsonl voice-metadata format (pure Python).

Includes the privacy guarantees: only typed, whitelisted fields are written."""
import json

import pytest

from follower.logic import AudioFile, AudioFileWriter, VoiceCommand, audio_path_for, \
    command_record, is_audio_file, level_record, rejected_record
from follower.logic.audio_file import AudioRecord, SILENCE_DB

ALLOWED_KEYS = {"level": {"type", "t", "db", "speech"},
                "command": {"type", "t", "command", "score"},
                "rejected": {"type", "t", "duration", "closest", "score"}}


def sample_records():
    return [level_record(0.25, -41.6, False),
            level_record(0.5, -17.2, True),
            rejected_record(0.71, 1.234, VoiceCommand.HIDE_SKELETON, -4.456),
            rejected_record(0.9, 6.0),
            command_record(1.0000001234567, VoiceCommand.STOP_FOLLOWING, -1.9876),
            level_record(1.25, -200.0, False)]


def test_round_trip(tmp_path):
    path = tmp_path / "s.audio.jsonl"
    with AudioFileWriter(path, source="microphone", kind="microphone", window=0.25,
                         recognizer="test", min_score=-3.0) as w:
        w.write_all(sample_records())
    f = AudioFile(path)
    assert f.header["format"] == "pose_follower.audio" and f.header["window"] == 0.25
    assert f.header["commands"] == ["start following", "stop following", "show skeleton",
                                    "hide skeleton"]
    recs = list(f.records())
    assert recs[0] == AudioRecord("level", 0.25, db=-42, speech=False)     # whole dB
    assert recs[2] == AudioRecord("rejected", 0.71, command=VoiceCommand.HIDE_SKELETON,
                                  score=-4.46, duration=1.23)
    assert recs[3].command is None and recs[3].score is None
    assert recs[4].t == 1.0000001234567          # full precision: replays use the exact time
    assert recs[4].command is VoiceCommand.STOP_FOLLOWING and recs[4].score == -1.99
    assert recs[5].db == SILENCE_DB
    assert [r.t for r in f.commands()] == [recs[4].t]


def test_only_whitelisted_fields_are_written(tmp_path):
    path = tmp_path / "s.audio.jsonl"
    with AudioFileWriter(path, source="microphone", kind="microphone", window=0.25) as w:
        w.write_all(sample_records())
    for line in path.read_text().splitlines()[1:]:
        d = json.loads(line)
        assert set(d) == ALLOWED_KEYS[d["type"]]
        for k, v in d.items():     # numbers / booleans / the fixed vocabulary only
            assert v is None or isinstance(v, (int, float, bool)) or \
                (k == "type") or v in {c.key for c in VoiceCommand}, (k, v)
    assert "no audio" in json.loads(path.read_text().splitlines()[0])["contains"]


def test_free_text_cannot_be_written(tmp_path):
    with AudioFileWriter(tmp_path / "s.audio.jsonl", source="m", kind="m", window=0.25) as w:
        with pytest.raises(TypeError):
            w.write(AudioRecord("command", 0.0, command="stop following please", score=-1))
        with pytest.raises(TypeError):
            w.write(AudioRecord("rejected", 0.0, command="what was said", duration=1))
        with pytest.raises(ValueError):
            w.write(AudioRecord("transcript", 0.0))
        assert w.records == 0


def test_records_must_be_in_time_order(tmp_path):
    with AudioFileWriter(tmp_path / "s.audio.jsonl", source="m", kind="m", window=0.25) as w:
        w.write(level_record(1.0, -30, False))
        w.write(level_record(1.0, -30, False))
        with pytest.raises(ValueError):
            w.write(level_record(0.5, -30, False))


def test_header_can_be_updated_on_close(tmp_path):
    path = tmp_path / "s.audio.jsonl"
    with AudioFileWriter(path, source="m", kind="m", window=0.25) as w:
        w.write(level_record(0.25, -30, False))
        w.update_header(records=1)
    f = AudioFile(path)
    assert f.header["records"] == 1 and len(list(f.records())) == 1


def test_rejects_other_files(tmp_path):
    bad = tmp_path / "x.audio.jsonl"
    bad.write_text('{"format": "pose_follower.landmarks", "version": 1}\n')
    with pytest.raises(ValueError):
        AudioFile(bad)
    bad.write_text('{"format": "pose_follower.audio", "version": 99}\n')
    with pytest.raises(ValueError):
        AudioFile(bad)
    bad.write_text('{"format": "pose_follower.audio", "version": 1}\n{"type": "level"}\n')
    with pytest.raises(ValueError, match=":2: bad audio record"):
        list(AudioFile(bad).records())


def test_names():
    assert is_audio_file("a/b.audio.jsonl") and not is_audio_file("b.landmarks.jsonl")
    assert audio_path_for("x/walk.landmarks.jsonl").as_posix() == "x/walk.audio.jsonl"
    assert audio_path_for("x/walk.mp4").as_posix() == "x/walk.audio.jsonl"
