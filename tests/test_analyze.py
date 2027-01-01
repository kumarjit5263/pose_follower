"""python -m follower.audio.analyze - looking at what the recognizer heard,
from a saved recording (re-running recognition) or from voice metadata."""
import wave

import numpy as np
import pytest

from follower.audio import analyze
from follower.logic import AudioFile, AudioFileWriter, VoiceCommand, command_record, \
    level_record, rejected_record
from tests import speech

needs_speech = pytest.mark.skipif(
    not speech.available() or __import__("importlib").util.find_spec("pocketsphinx") is None,
    reason="needs pocketsphinx and espeakng-loader")


def write_wav(path, x, rate=16000):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.clip(np.round(x), -32768, 32767).astype("<i2").tobytes())


def test_metadata_of_a_latched_session_is_flagged(tmp_path, capsys):
    """What the two failing sessions looked like: speech 'detected' all the time,
    and utterances that only ended at the 5 s limit."""
    path = tmp_path / "s.audio.jsonl"
    with AudioFileWriter(path, source="microphone", kind="microphone", window=0.25,
                         min_score=-3.5, recognizer="test") as w:
        for i in range(1, 241):
            t = i * 0.25
            w.write(level_record(t, -55 if i % 10 else -33, i > 8))
            if i == 20:
                w.write(command_record(t, VoiceCommand.STOP_FOLLOWING, -1.79))
            if i in (100, 200):
                w.write(rejected_record(t, 5.01))
    assert analyze.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "speech       detected in 97% of the time" in out
    assert "the detector may be taking background noise for speech" in out
    assert "most rejections were over-long" in out
    assert 'COMMAND "stop following" (score -1.79)' in out
    assert "rejected 5.0 s of speech - over 5 s" in out
    assert "  00:00.0  ........####" in out                       # the timeline


def test_missing_file(tmp_path, capsys):
    assert analyze.main([str(tmp_path / "nope.mp3")]) == 1


@pytest.mark.audio
@needs_speech
@pytest.mark.parametrize("rate", [16000, 44100])
def test_recording_is_rerun_through_the_live_pipeline(tmp_path, capsys, rate):
    x, _ = speech.build_stream([(0.6, "hide skeleton"), (2.6, "nice weather"),
                                (4.6, "stop following")], sample_rate=rate)
    write_wav(tmp_path / "s.wav", x, rate)
    out_meta = tmp_path / "s.audio.jsonl"
    assert analyze.main([str(tmp_path / "s.wav"), "--write", str(out_meta)]) == 0
    out = capsys.readouterr().out
    assert out.count("COMMAND") == 2 and 'COMMAND "hide skeleton"' in out
    assert "rejected - " in out and f"{rate} Hz -> 16 kHz" in out
    commands = AudioFile(out_meta).commands()
    assert [c.command for c in commands] == [VoiceCommand.HIDE_SKELETON,
                                             VoiceCommand.STOP_FOLLOWING]
    assert 1.4 < commands[0].t < 2.6 and 5.4 < commands[1].t < 6.6   # times in the recording


@pytest.mark.audio
@needs_speech
def test_threshold_option(tmp_path, capsys):
    x, _ = speech.build_stream([(0.6, "hide skeleton")])
    write_wav(tmp_path / "s.wav", x)
    assert analyze.main([str(tmp_path / "s.wav"), "--threshold", "0"]) == 0
    out = capsys.readouterr().out
    assert "COMMAND" not in out and 'rejected - closest "hide skeleton"' in out
