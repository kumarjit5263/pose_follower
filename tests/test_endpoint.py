"""follower.audio.endpoint - finding utterances in live audio (pure numpy).

The regression at the heart of this: in a real session the old detector took
room noise for speech ~95% of the time, so utterances never ended and every
command after the first few seconds was lost. These rooms reproduce that kind
of microphone (tests/rooms.py); the detector must find each burst of speech,
and never get stuck in "speech"."""
import numpy as np
import pytest

from follower.audio.endpoint import FRAME_SECONDS, SpeechDetector, band_db
from tests.rooms import EFFECTS, NOISES, SR, babble, colored, degrade, room

T = np.arange(480) / SR


def segments(x, **kw):
    """[(start_s, end_s)] the detector finds in ``x``, and the fraction of time in speech."""
    d = SpeechDetector(SR, **kw)
    x = np.clip(np.round(x), -32768, 32767).astype("<i2")
    out, start, speech = [], None, 0
    n = len(x) // 480
    for i in range(n):
        ev = d.process(x[i * 480:(i + 1) * 480])
        speech += d.in_speech
        if ev and ev[0] == "start":
            start = ev[1]
        elif ev and ev[0] == "end":
            out.append((start * FRAME_SECONDS, ev[1] * FRAME_SECONDS))
    if d.in_speech:
        out.append((start * FRAME_SECONDS, None))
    return out, speech / n


# ---- the speech-band level --------------------------------------------------------
def test_band_level_ignores_dc_hum_and_measures_speech_frequencies():
    assert band_db(32767 * np.sin(2 * np.pi * 1000 * T), SR) == pytest.approx(-3.0, abs=0.2)
    assert band_db(32767 * np.sin(2 * np.pi * 60 * T), SR) < -40          # mains hum
    assert band_db(np.full(480, 5000.0), SR) < -90                          # DC offset
    assert band_db(np.zeros(480), SR) < -100


# ---- finding speech in real-microphone conditions -------------------------------------
BURSTS = [(1.5, babble(1.2, 1)), (5.0, babble(1.5, 2)), (9.0, babble(1.0, 3))]


@pytest.mark.parametrize("noise", NOISES)
@pytest.mark.parametrize("effect", (None,) + EFFECTS)
def test_each_burst_is_found_and_the_detector_never_latches(noise, effect):
    x, spans = room(BURSTS, noise, total=13)
    found, speech = segments(degrade(x, effect) if effect else x)
    assert all(fe is not None for _, fe in found), found            # always ends
    for s, e in spans:                                               # each burst found...
        match = [(fs, fe) for fs, fe in found if abs(fs - s) < 0.25]
        # ...ending after it (later when gain wander keeps the level up)
        assert len(match) == 1 and e - 0.2 < match[0][1] < e + 2.0, (found, spans)
    extra = [(fs, fe) for fs, fe in found if all(abs(fs - s) >= 0.25 for s, _ in spans)]
    assert all(fe - fs < 0.8 for fs, fe in extra), extra            # e.g. a cluster of clicks
    assert speech < 0.5                          # ~3.7 s of 13 s is speech


@pytest.mark.parametrize("noise", ["white", "pink", "fan", "hum"])
def test_clicks_alone_are_not_speech(noise):
    x, _ = room([], noise, total=10)
    found, speech = segments(degrade(x, "clicks"))
    assert found == [] and speech == 0


def test_a_room_that_gets_much_louder_does_not_latch():
    """A fan switching on (+20 dB) looks like speech at first - it must end within seconds."""
    rng = np.random.default_rng(0)
    x = colored(12 * SR, "pink", rng) * 32768 * 10 ** (-55 / 20)
    x[3 * SR:] += colored(9 * SR, "fan", rng) * 32768 * 10 ** (-35 / 20)
    found, _ = segments(x)
    assert len(found) == 1 and found[0][1] is not None and found[0][1] - found[0][0] < 4.5


def test_after_a_long_sound_it_is_ready_again_at_once():
    """A continuous sound (TV, a long conversation) is "speech" while it lasts -
    but as soon as it stops, the next utterance is found as usual."""
    x, _ = room([(1.0, babble(10.0)), (12.0, babble(1.2, 5))], "white", total=15)
    found, _ = segments(x)
    assert len(found) == 2 and found[0][1] < 11.8 and abs(found[1][0] - 12.0) < 0.25


def test_nothing_is_speech_in_digital_silence_or_at_a_whisper_of_a_level():
    found, speech = segments(np.zeros(5 * SR))
    assert found == [] and speech == 0
    x = np.zeros(5 * SR)
    x[SR:2 * SR] = babble(1.0) * 32768 * 10 ** (-95 / 20)       # below MIN_SPEECH_DB
    assert segments(x)[0] == []


def test_needs_a_moment_of_audio_before_it_detects_anything():
    x = babble(2.0) * 32768 * 10 ** (-30 / 20)                 # speech from the first sample
    found, _ = segments(np.concatenate([x, np.zeros(SR)]))
    assert all(s >= 0.25 for s, _ in found)                    # calibration (0.3 s)


def test_force_end():
    d = SpeechDetector(SR)
    x, _ = room([(1.0, babble(2.0))], "white", total=4)
    x = np.round(x).astype("<i2")
    for i in range(0, int(1.5 * SR), 480):
        d.process(x[i:i + 480])
    assert d.in_speech
    d.force_end()
    assert not d.in_speech
