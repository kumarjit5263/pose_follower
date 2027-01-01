"""follower.audio - the command recognizer and the live microphone listener.

No microphone needed: a fake sounddevice module (tests/fake_audio.py) "hears"
synthetic speech (tests/speech.py). Tests that need real speech recognition
are marked ``audio`` and skipped if pocketsphinx / espeakng-loader are missing.
Failure handling is tested with fakes only, so it runs everywhere.
"""
import builtins
import sys
import time

import numpy as np
import pytest

from follower.audio.listener import Resampler, VoiceListener, VoiceState, VoiceUnavailable, \
    import_sounddevice, list_microphones, parse_device
from follower.logic import VoiceCommand, level_record
from tests import speech
from tests.fake_audio import FakeSoundDevice

needs_speech = pytest.mark.skipif(
    not speech.available() or __import__("importlib").util.find_spec("pocketsphinx") is None,
    reason="needs pocketsphinx and espeakng-loader")


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            return False
        time.sleep(0.02)
    return True


class SilentRecognizer:
    """Stands in for CommandRecognizer where recognition isn't the point."""

    def __init__(self, min_score=-3.0):
        self.fed = 0

    in_speech = False

    def feed(self, pcm):
        self.fed += len(pcm)
        return []


def silent_listener(mic, **kw):
    return VoiceListener(backend=mic, recognizer_factory=SilentRecognizer, **kw)


# ---- resampling -------------------------------------------------------------------
@pytest.mark.parametrize("rate", [48000, 44100, 22050, 8000])
def test_resampler_rate_and_block_independence(rate):
    x = np.sin(np.arange(rate) * 2 * np.pi * 440 / rate) * 10000        # 1 s of 440 Hz
    whole = Resampler(rate)(x)
    r = Resampler(rate)
    blocks = np.concatenate([r(x[i:i + 1234]) for i in range(0, len(x), 1234)])
    assert abs(len(whole) - 16000) <= 1 and np.allclose(blocks, whole[:len(blocks)])
    assert abs(len(blocks) - len(whole)) <= 1
    # the tone survives (amplitude ~ preserved, well below Nyquist)
    assert 8000 < np.abs(whole[100:-100]).max() < 10500


def test_resampler_attenuates_what_would_alias():
    rate = 48000
    x = np.sin(np.arange(rate) * 2 * np.pi * 15000 / rate) * 10000      # above 8 kHz
    y = Resampler(rate)(x)
    assert np.abs(y).max() < 0.35 * 10000


# ---- failures never raise: the listener just turns OFF with a reason ----------------------
def test_missing_sounddevice_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", None)          # -> ImportError
    with pytest.raises(VoiceUnavailable, match="sounddevice is not installed"):
        import_sounddevice()
    lis = VoiceListener(recognizer_factory=SilentRecognizer).start()
    assert wait_for(lambda: lis.state is VoiceState.OFF)
    assert "sounddevice is not installed" in lis.message
    assert lis.poll() == [] and not lis.active
    lis.close()


def test_missing_portaudio_library(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real_import(name, *a, **kw)

    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(VoiceUnavailable, match="libportaudio2"):
        import_sounddevice()
    with pytest.raises(VoiceUnavailable):
        list_microphones()


def test_a_failed_import_is_remembered(monkeypatch):
    """After a failed import Python can hand out a half-loaded module; both the
    microphone and the speaker must report the real reason."""
    real_import = builtins.__import__
    calls = []

    def fake_import(name, *a, **kw):
        if name == "sounddevice":
            calls.append(name)
            if len(calls) > 1:
                return type(sys)("sounddevice")        # half-loaded: no query_devices
            raise OSError("PortAudio library not found")
        return real_import(name, *a, **kw)

    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    for _ in range(2):
        with pytest.raises(VoiceUnavailable, match="PortAudio library not found"):
            import_sounddevice()
    assert len(calls) == 1


def test_a_half_loaded_sounddevice_is_rejected(monkeypatch):
    monkeypatch.setitem(sys.modules, "sounddevice", type(sys)("sounddevice"))
    with pytest.raises(VoiceUnavailable, match="failed to load"):
        import_sounddevice()


def test_missing_speech_recognizer():
    def no_pocketsphinx(min_score):
        raise ImportError("No module named 'pocketsphinx'")

    lis = VoiceListener(backend=FakeSoundDevice(), recognizer_factory=no_pocketsphinx).start()
    assert wait_for(lambda: lis.state is VoiceState.OFF)
    assert "speech recognizer is not installed" in lis.message


@pytest.mark.parametrize("mic, device, message", [
    (FakeSoundDevice(no_devices=True), None, "no microphone found"),
    (FakeSoundDevice(), "Webcam", "no microphone matching 'Webcam'"),
    (FakeSoundDevice(fail_on_open=RuntimeError("Device unavailable [PaErrorCode -9985]")),
     None, "cannot open Test Mic"),
])
def test_no_usable_microphone(mic, device, message):
    lis = silent_listener(mic, device=device).start()
    assert wait_for(lambda: lis.state is VoiceState.OFF)
    assert message in lis.message
    lis.close()


def test_microphone_that_stops_delivering_audio():
    mic = FakeSoundDevice(np.zeros(1600), then="stop")             # 0.1 s, then unplugged
    lis = silent_listener(mic).start()
    assert wait_for(lambda: lis.state is VoiceState.LISTENING)
    assert wait_for(lambda: lis.state is VoiceState.OFF, timeout=5)
    assert "stopped delivering audio" in lis.message
    assert mic.closed                                              # stream cleaned up


def test_a_crashing_recognizer_turns_voice_off_instead_of_raising():
    class Broken(SilentRecognizer):
        def feed(self, pcm):
            raise RuntimeError("boom")

    lis = VoiceListener(backend=FakeSoundDevice(np.zeros(16000)), recognizer_factory=Broken)
    lis.start()
    assert wait_for(lambda: lis.state is VoiceState.OFF)
    assert "RuntimeError: boom" in lis.message


def test_close_is_quick_and_idempotent():
    lis = silent_listener(FakeSoundDevice(np.zeros(16000))).start()
    assert wait_for(lambda: lis.state is VoiceState.LISTENING)
    t = time.monotonic()
    lis.close()
    lis.close()
    assert time.monotonic() - t < 1.5 and lis.state is VoiceState.OFF


def test_list_microphones_and_device_spec():
    mics = list_microphones(FakeSoundDevice())
    assert mics == [{"index": 0, "name": "Test Mic", "default": True}]   # speakers excluded
    assert parse_device("2") == 2 and parse_device(" USB ") == "USB" and parse_device(None) is None


# ---- levels, timing and what is published ----------------------------------------------
def test_level_records_and_clock_stamps():
    tone = np.sin(np.arange(16000) * 2 * np.pi * 300 / 16000) * 3276.8   # -23 dBFS RMS
    mic = FakeSoundDevice(np.concatenate([np.zeros(8000), tone, np.zeros(8000)]), speed=8)
    lis = silent_listener(mic).start()
    assert wait_for(lambda: lis.audio_seconds >= 2.0)
    lis.close()
    recs = lis.poll()
    assert all(r.type == "level" for r in recs)
    assert [r.t for r in recs] == sorted(r.t for r in recs)       # stamped in order
    dbs = [r.db for r in recs]
    assert min(dbs) == -90 and -24 <= max(dbs) <= -22
    assert 7 <= len(recs) <= 10                                   # 0.25 s windows


def test_poll_returns_exactly_the_records_stamped_up_to_a_time():
    now = [0.0]
    lis = VoiceListener(backend=FakeSoundDevice(), recognizer_factory=SilentRecognizer,
                        clock=lambda: now[0])
    for t in (1.0, 2.0, 2.0, 3.0):
        now[0] = t
        lis._publish(lambda stamp: level_record(stamp, -30, False))
    assert [r.t for r in lis.poll(0.5)] == []
    assert [r.t for r in lis.poll(2.0)] == [1.0, 2.0, 2.0]
    assert [r.t for r in lis.poll()] == [3.0]


# ---- real recognition of synthetic speech ----------------------------------------------
COMMANDS = [c.phrase for c in VoiceCommand]
# Other speech, well clear of the threshold. (Near-misses - "stopped following",
# "starting to follow" - can score close to it and occasionally pass, a documented
# limitation, so they aren't listed.)
NOT_COMMANDS = ["hello there", "the weather is nice today", "I am following the recipe",
                "what are you doing", "hide and seek", "please stop"]


@pytest.fixture(scope="module")
def recognized():
    """Every phrase, spoken once, through one recognizer: {text: [Utterance]}."""
    if not speech.available():
        pytest.skip("needs espeakng-loader")
    from follower.audio.recognizer import CommandRecognizer
    rec = CommandRecognizer()
    out = {}
    for text in COMMANDS + NOT_COMMANDS:
        x, _ = speech.build_stream([(0.5, text)], seed=len(text))
        out[text] = rec.feed(speech.to_pcm(x)) + rec.flush()
    return out


@pytest.mark.audio
@needs_speech
@pytest.mark.parametrize("text", COMMANDS)
def test_each_command_is_recognized(recognized, text):
    [u] = recognized[text]
    assert u.command is VoiceCommand.from_phrase(text) and u.score > -3.0


@pytest.mark.audio
@needs_speech
@pytest.mark.parametrize("text", NOT_COMMANDS)
def test_other_speech_is_not_a_command(recognized, text):
    assert recognized[text] and all(u.command is None for u in recognized[text])


@pytest.mark.audio
@needs_speech
def test_recognizer_results_do_not_depend_on_chunk_size():
    from follower.audio.recognizer import CommandRecognizer
    x, _ = speech.build_stream([(0.4, "stop following"), (2.2, "hello there"),
                                (3.8, "show skeleton")])
    pcm = speech.to_pcm(x)
    results = []
    for chunk in (960, 3200, 777):
        rec = CommandRecognizer()
        got = [u for i in range(0, len(pcm), chunk) for u in rec.feed(pcm[i:i + chunk])]
        results.append([(u.command, u.closest, u.score) for u in got + rec.flush()])
    assert results[0] == results[1] == results[2]
    assert [c for c, _, _ in results[0]] == [VoiceCommand.STOP_FOLLOWING, None,
                                             VoiceCommand.SHOW_SKELETON]


@pytest.mark.audio
@needs_speech
def test_preroll_recovers_clipped_first_sounds():
    """The endpointer notices speech late; without the pre-roll the "s" of
    "start" is lost and the command fails."""
    from follower.audio.recognizer import CommandRecognizer
    x, _ = speech.build_stream([(0.3, "start following")], seed=5)
    scores = {}
    for preroll in (0.0, 0.3):
        rec = CommandRecognizer(preroll=preroll)
        [u] = rec.feed(speech.to_pcm(x)) + rec.flush()
        scores[preroll] = u.score
    assert scores[0.3] > -3.0 and scores[0.3] > scores[0.0]


@pytest.mark.audio
@needs_speech
def test_long_speech_is_not_decoded_as_a_command():
    from follower.audio.recognizer import CommandRecognizer
    text = "stop following " * 6                               # ~6 s without a pause
    x, _ = speech.build_stream([(0.3, text)])
    [u] = CommandRecognizer(max_utterance=4.0).feed(speech.to_pcm(x))   # the rest is skipped
    assert u.command is None and u.closest is None and u.duration >= 3.9


@pytest.mark.audio
@needs_speech
@pytest.mark.parametrize("rate", [16000, 48000, 44100])
def test_listener_recognizes_commands_from_a_microphone(rate):
    """The whole live path: PortAudio-style callback thread -> queue -> worker
    (resampling if the microphone can't do 16 kHz) -> recognizer -> records."""
    x, spans = speech.build_stream([(0.3, "hide skeleton"), (2.0, "what a lovely day"),
                                    (4.0, "stop following")], sample_rate=rate)
    mic = FakeSoundDevice(x, rate=rate, speed=4.0)
    lis = VoiceListener(backend=mic).start()
    assert wait_for(lambda: lis.audio_seconds >= len(x) / rate - 0.1, timeout=20), lis.message
    lis.close()
    assert mic.opened_rate == rate and lis.capture_rate == rate and lis.dropped_blocks == 0
    recs = lis.poll()
    commands = [r.command for r in recs if r.type == "command"]
    assert commands == [VoiceCommand.HIDE_SKELETON, VoiceCommand.STOP_FOLLOWING]
    assert [r.type for r in recs].count("rejected") == 1
    assert any(r.type == "level" and r.speech for r in recs)
    assert any(r.type == "level" and not r.speech for r in recs)


# ---- regression: a real session where voice commands "barely worked" ------------------------
# Room noise ~-55 dBFS with speech ~-33 dBFS; the old detector took the noise for speech ~95%
# of the time, so utterances never ended and commands were lost. These rooms reproduce it.
ROOM_SCRIPT = [(1.5, "stop following"), (5.0, "start following"), (9.0, "hide skeleton"),
               (13.0, "show skeleton"), (17.0, "hello there how are you"),
               (21.0, "stop following"), (25.0, "hide skeleton")]
ROOM_CASES = [("pink", "agc"), ("fan", "agc"), ("fan", "dropouts"), ("hum", "dc"),
              ("white", "clicks"), ("pink", None)]


@pytest.fixture(scope="module")
def spoken_script():
    if not speech.available():
        pytest.skip("needs espeakng-loader")
    return [(t, speech.speak(text)) for t, text in ROOM_SCRIPT]


@pytest.mark.audio
@needs_speech
@pytest.mark.parametrize("noise, effect", ROOM_CASES)
def test_commands_are_heard_in_a_real_microphones_conditions(spoken_script, noise, effect):
    from follower.audio.recognizer import CommandRecognizer
    from tests.rooms import degrade, room
    x, _ = room(spoken_script, noise)
    pcm = speech.to_pcm(degrade(x, effect) if effect else x)
    rec = CommandRecognizer()
    got, in_speech, blocks = [], 0, 0
    for i in range(0, len(pcm), 3200):              # 0.1 s blocks, as from the microphone
        got += rec.feed(pcm[i:i + 3200])
        in_speech += rec.in_speech
        blocks += 1
    got += rec.flush()
    assert [u.command.phrase for u in got if u.command] == \
        [text for _, text in ROOM_SCRIPT if "hello" not in text]
    assert all(u.duration < 4 for u in got)          # every utterance ended
    assert in_speech / blocks < 0.6                  # not "speech" all the time


# ---- muting: the app's own announcements are not listened to --------------------------------
@pytest.mark.audio
@needs_speech
def test_audio_captured_while_muted_is_not_recognized():
    x, _ = speech.build_stream([(0.6, "stop following"), (3.0, "hide skeleton")])
    mic = FakeSoundDevice(x, speed=2)
    lis = VoiceListener(backend=mic).start()
    assert wait_for(lambda: mic.stream_started is not None)
    t0 = mic.stream_started - 0.1                        # clock time of the first sample
    lis.mute(t0, t0 + 2.4 / 2)                           # the first 2.4 s (at 2x speed)
    assert wait_for(lambda: lis.audio_seconds >= len(x) / 16000 - 0.1, timeout=20)
    lis.close()
    recs = lis.poll()
    assert [r.command for r in recs if r.type == "command"] == [VoiceCommand.HIDE_SKELETON]
    assert not any(r.type == "rejected" for r in recs)  # muted speech isn't even judged
    assert any(r.type == "level" and r.db > -40 for r in recs[:8])   # but its level is shown


# ---- muted by the user (thumbs up): nothing heard, measured or saved ---------------------------
@pytest.mark.audio
@needs_speech
def test_a_muted_microphone_hears_measures_and_saves_nothing():
    x, _ = speech.build_stream([(0.6, "stop following"), (3.0, "hide skeleton")])
    mic = FakeSoundDevice(x, speed=2)
    saved = []
    lis = VoiceListener(backend=mic, tap=lambda start, block: saved.append((start, block.copy())))
    lis.set_muted(True, 0.0)                              # muted from the start...
    lis.start()
    assert wait_for(lambda: mic.stream_started is not None)
    t0 = mic.stream_started - 0.1                         # clock time of the first sample
    lis.set_muted(False, t0 + 2.4 / 2)                    # ...for the first 2.4 s (2x speed)
    assert wait_for(lambda: mic.position >= len(x) + 3200, timeout=20)
    time.sleep(0.3)
    lis.close()
    recs = lis.poll()
    assert [r.command for r in recs if r.type == "command"] == [VoiceCommand.HIDE_SKELETON]
    assert not any(r.type == "rejected" for r in recs)
    assert min(r.t for r in recs if r.type == "level") >= t0 + 1.2   # no levels while muted
    muted = [b for start, b in saved if start + len(b) / 16000 / 2 <= t0 + 1.2]
    heard = [b for start, b in saved if start >= t0 + 1.3]
    assert muted and all(not b.any() for b in muted)      # saved as silence
    assert heard and any(np.abs(b).max() > 1000 for b in heard)
    assert not lis.muted


@pytest.mark.audio
@needs_speech
@pytest.mark.parametrize("text", COMMANDS)
def test_commands_in_digital_silence(text):
    """Microphones with noise suppression deliver exact zeros between words; such
    utterances used to get no result at all (log-energy of zeros = -inf)."""
    from follower.audio.recognizer import CommandRecognizer
    x = np.concatenate([np.zeros(16000), speech.speak(text), np.zeros(24000)])
    rec = CommandRecognizer()
    [u] = rec.feed(speech.to_pcm(x)) + rec.flush()
    assert u.command is VoiceCommand.from_phrase(text), u
