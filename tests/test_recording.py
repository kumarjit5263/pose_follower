"""follower.audio.recording - saving the microphone audio (--save-audio):
lined up with session time 0, in MP3 / FLAC / WAV, with a WAV fallback when
no encoder is available, and safe to close while audio is still arriving."""
import sys
import threading
import wave

import numpy as np
import pytest

from follower.audio.recording import AudioRecorder

SR = 16000


def ramp(n, start=0):
    """Distinct, recognisable sample values (so alignment can be checked exactly)."""
    return ((np.arange(start, start + n) % 20000) - 10000).astype("<i2")


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, SR, 2)
        return np.frombuffer(w.readframes(w.getnframes()), "<i2")


def test_audio_before_the_first_frame_is_dropped(tmp_path):
    t0 = {"v": None}
    rec = AudioRecorder(tmp_path, "s", "wav", session_start=lambda: t0["v"])
    rec.write_block(100.0, ramp(1600, 0))          # 100.0 - 100.1 s: before the session
    rec.write_block(100.1, ramp(1600, 1600))
    t0["v"] = 100.05                               # first video frame at 100.05 s
    rec.write_block(100.2, ramp(1600, 3200))
    assert rec.close() == tmp_path / "s.wav"
    x = read_wav(tmp_path / "s.wav")
    assert np.array_equal(x, ramp(4000, 800))      # sample 0 = session time 0


def test_a_microphone_that_starts_late_is_padded_with_silence(tmp_path):
    rec = AudioRecorder(tmp_path, "s", "wav", session_start=lambda: 50.0)
    rec.write_block(50.25, ramp(1600))
    rec.close()
    x = read_wav(tmp_path / "s.wav")
    assert np.all(x[:4000] == 0) and np.array_equal(x[4000:], ramp(1600))


def test_nothing_recorded_leaves_no_file(tmp_path):
    rec = AudioRecorder(tmp_path, "s", "mp3", session_start=lambda: None)
    rec.write_block(1.0, ramp(1600))               # the camera never delivered a frame
    assert rec.close() is None and list(tmp_path.iterdir()) == []
    rec = AudioRecorder(tmp_path, "t", "wav", session_start=lambda: 0.0)
    assert rec.close() is None and list(tmp_path.iterdir()) == []


def test_blocks_after_close_are_ignored_and_close_is_idempotent(tmp_path):
    rec = AudioRecorder(tmp_path, "s", "wav", session_start=lambda: 0.0)
    rec.write_block(0.0, ramp(1600))
    path = rec.close()
    rec.write_block(0.1, ramp(1600))
    assert rec.close() == path and len(read_wav(path)) == 1600


def test_writing_while_closing_from_another_thread(tmp_path):
    rec = AudioRecorder(tmp_path, "s", "wav", session_start=lambda: 0.0)
    stop = threading.Event()

    def listener():
        t = 0.0
        while not stop.is_set():
            rec.write_block(t, ramp(160))
            t += 0.01

    th = threading.Thread(target=listener)
    th.start()
    while rec.samples < 16000:
        pass
    rec.close()
    stop.set()
    th.join()
    assert len(read_wav(tmp_path / "s.wav")) == rec.samples


@pytest.mark.parametrize("fmt", ["mp3", "flac"])
def test_compressed_formats(tmp_path, fmt):
    sf = pytest.importorskip("soundfile")
    tone = (np.sin(np.arange(2 * SR) * 2 * np.pi * 440 / SR) * 8000).astype("<i2")
    rec = AudioRecorder(tmp_path, "s", fmt, session_start=lambda: 0.0)
    if rec.fell_back:
        pytest.skip(f"this libsndfile can't write {fmt}")
    for i in range(0, len(tone), 1600):
        rec.write_block(i / SR, tone[i:i + 1600])
    assert rec.close() == tmp_path / f"s.{fmt}"
    y, rate = sf.read(str(tmp_path / f"s.{fmt}"), dtype="int16")
    assert rate == SR and len(y) == len(tone)      # same length (no encoder padding)
    if fmt == "flac":
        assert np.array_equal(y, tone)             # lossless
    else:
        assert np.corrcoef(y.astype(float), tone.astype(float))[0, 1] > 0.99   # lossy, aligned


def test_falls_back_to_wav_without_soundfile(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "soundfile", None)           # -> ImportError
    rec = AudioRecorder(tmp_path, "s", "mp3", session_start=lambda: 0.0)
    assert rec.fell_back and rec.format == "wav" and rec.path == tmp_path / "s.wav"
    rec.write_block(0.0, ramp(1600))
    rec.close()
    assert len(read_wav(tmp_path / "s.wav")) == 1600


def test_unknown_format():
    with pytest.raises(ValueError):
        AudioRecorder("/tmp", "s", "ogg")
