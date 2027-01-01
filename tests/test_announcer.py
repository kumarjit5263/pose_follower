"""Spoken announcements: what is said when (pure logic), and the Announcer -
engines, playback on a (fake) speaker, and that nothing ever breaks the app."""
import stat
import sys
import time

import numpy as np
import pytest

from follower.audio import tts
from follower.audio.announcer import Announcer, AnnouncerState
from follower.logic import FrameResult, Status, announcements
from tests.fake_audio import FakeSoundDevice

needs_espeak = pytest.mark.skipif(not tts.available(), reason="needs espeakng-loader")


def wait_for(cond, timeout=10.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            return False
        time.sleep(0.02)
    return True


def fake_synth(text, voice="en-us"):
    """0.05 s of tone per character, at espeak's rate."""
    n = int(0.05 * 22050 * max(len(text), 1))
    return (np.sin(np.arange(n) * 2 * np.pi * 300 / 22050) * 8000).astype(np.int16), 22050


# ---- what is said ---------------------------------------------------------------------
def test_one_announcement_per_change():
    r = lambda **kw: FrameResult(following=True, status=Status.FOLLOWING, **kw)   # noqa: E731
    assert announcements(r()) == []
    assert announcements(r(toggled=True, toggled_stop=True)) == ["Tracking stopped"]
    assert announcements(r(toggled=True, toggled_resume=True)) == ["Tracking started"]
    assert announcements(r(toggled_draw=True, show_skeleton=False)) == ["Skeleton hidden"]
    assert announcements(r(toggled_draw=True, show_skeleton=True)) == ["Skeleton shown"]


@pytest.mark.audio
@needs_espeak
def test_the_app_cant_mistake_its_own_announcements_for_commands():
    pytest.importorskip("pocketsphinx")
    from follower.audio.recognizer import CommandRecognizer
    from follower.audio.announcer import ESPEAK_VOICE
    from follower.logic.announcements import PHRASES
    from tests.speech import speak, to_pcm
    for phrase in PHRASES:                               # in the announcement voice
        said = speak(phrase, voice=ESPEAK_VOICE)
        x = np.concatenate([np.zeros(8000), said, np.zeros(16000)])
        x = x + np.random.default_rng(0).normal(0, 150, len(x))
        r = CommandRecognizer(min_score=-4.5)           # even far below the threshold
        got = r.feed(to_pcm(x)) + r.flush()
        assert got and [u.command for u in got if u.command] == [], (phrase, got)


# ---- the Announcer ------------------------------------------------------------------------
def test_plays_each_announcement_on_the_speaker_and_reports_when():
    speaker = FakeSoundDevice(speed=4)
    plays = []
    ann = Announcer(["espeak"], on_play=lambda s, e: plays.append((s, e)), backend=speaker,
                    synthesize=fake_synth).start()
    ann.say("Tracking stopped")
    ann.say("Skeleton shown")
    assert wait_for(lambda: len(ann.spoken) == 2)
    ann.close()
    assert ann.spoken == ["Tracking stopped", "Skeleton shown"]
    assert [len(x) for _, x in speaker.played] == [len(fake_synth(t)[0]) for t in ann.spoken]
    assert ann.state is AnnouncerState.READY and "espeak-ng (en-us+f2) on Speakers" in ann.message
    assert len(plays) == 4                              # start (expected end) + real end, each
    for start, end in plays:
        assert end > start


def test_resamples_for_a_speaker_that_only_takes_48k():
    speaker = FakeSoundDevice(speed=8, output_rates=[48000])
    ann = Announcer(["espeak"], backend=speaker, synthesize=fake_synth).start()
    ann.say("ok")
    assert wait_for(lambda: ann.spoken)
    ann.close()
    [(rate, x)] = speaker.played
    assert rate == 48000 and abs(len(x) - len(fake_synth("ok")[0]) * 48000 / 22050) <= 1


@needs_espeak
def test_real_espeak_speech():
    speaker = FakeSoundDevice(speed=8)
    ann = Announcer(["espeak"], backend=speaker).start()
    ann.say("Tracking started")
    assert wait_for(lambda: ann.spoken)
    ann.close()
    [(rate, x)] = speaker.played
    assert rate == 22050 and 0.6 < len(x) / rate < 2.0 and np.abs(x).max() > 5000


@pytest.mark.parametrize("engines, speaker, message", [
    ([], FakeSoundDevice(), "no speech engine configured"),
    (["espeak"], FakeSoundDevice(no_output=True), "No output device"),
    (["say"], None, "'no-such-say-command' command not found"),
    (["speakandspell"], None, "unknown engine"),
])
def test_no_speech_output_turns_it_off_quietly(engines, speaker, message):
    ann = Announcer(engines, backend=speaker, synthesize=fake_synth,
                    say_command="no-such-say-command").start()
    assert wait_for(lambda: ann.state is AnnouncerState.OFF)
    assert message in ann.message and not ann.active
    ann.say("Tracking stopped")                          # ignored, no error
    assert ann.status_change().startswith("off - no speech output")
    ann.close()


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script")
def test_falls_back_to_the_next_engine(tmp_path):
    """espeak can't play (no speaker device), so `say` is used."""
    make_fake_say(tmp_path)
    ann = Announcer(["espeak", "say"], backend=FakeSoundDevice(no_output=True),
                    synthesize=fake_synth, say_command=str(tmp_path / "say")).start()
    ann.say("Tracking stopped")
    assert wait_for(lambda: ann.spoken == ["Tracking stopped"])
    ann.close()
    assert ann.state is AnnouncerState.READY and "macOS speech" in ann.message


MAC_VOICES = {"Alex": "en_US", "Daniel": "en_GB", "Samantha": "en_US", "Allison": "en_US",
              "Grandma (English (US))": "en_US"}


def make_fake_say(folder, voices=MAC_VOICES):
    """A `say` command like macOS's: `say -v ?` lists ``voices``; otherwise it writes
    its arguments to said.txt and 'speaks' for 0.2 s."""
    path = folder / "say"
    log = folder / "said.txt"
    listing = "".join(f"{name:<19} {lang:<8} # Hello! My name is {name}.\\n"
                      for name, lang in voices.items())
    path.write_text('#!/bin/sh\n'
                    f'if [ "$1" = "-v" ] && [ "$2" = "?" ]; then printf "{listing}"; exit 0; fi\n'
                    f'echo "$*" >> "{log}"\nsleep 0.2\n')
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script")
def test_macos_say_engine(tmp_path):
    make_fake_say(tmp_path)
    plays = []
    ann = Announcer(["say"], on_play=lambda s, e: plays.append((s, e)),
                    say_command=str(tmp_path / "say")).start()
    ann.say("Tracking started")
    ann.say("Skeleton hidden")
    assert wait_for(lambda: len(ann.spoken) == 2)
    ann.close()
    assert (tmp_path / "said.txt").read_text().splitlines() == [
        "-v Samantha Tracking started", "-v Samantha Skeleton hidden"]     # American female
    assert "macOS speech ('say', voice Samantha)" in ann.message
    real = [plays[1], plays[3]]                          # (start, real end) of each
    assert all(end - start >= 0.2 for start, end in real)   # muted as long as it spoke


def test_a_failing_speaker_turns_it_off():
    class Broken(FakeSoundDevice):
        def OutputStream(self, **kw):                     # noqa: N802
            raise RuntimeError("Device unavailable")

    ann = Announcer(["espeak"], backend=Broken(), synthesize=fake_synth).start()
    ann.say("Tracking stopped")
    assert wait_for(lambda: ann.state is AnnouncerState.OFF)
    assert "speech output failed (RuntimeError: Device unavailable)" in ann.message
    ann.close()


def test_a_backlog_keeps_the_newest_announcements():
    speaker = FakeSoundDevice(speed=0.5)                 # slow: 2x real time
    ann = Announcer(["espeak"], backend=speaker, synthesize=fake_synth).start()
    assert wait_for(lambda: ann.state is AnnouncerState.READY)
    for i in range(10):
        ann.say(f"message {i}")
    waiting = list(ann._queue.queue)
    ann.close(timeout=0.1)
    assert ann.dropped >= 5 and len(waiting) <= 4 and waiting[-1] == "message 9"


def test_close_is_quick_and_idempotent():
    ann = Announcer(["espeak"], backend=FakeSoundDevice(), synthesize=fake_synth).start()
    assert wait_for(lambda: ann.state is AnnouncerState.READY)
    t = time.monotonic()
    ann.close()
    ann.close()
    assert time.monotonic() - t < 1.0


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script")
@pytest.mark.parametrize("voices, expected", [
    ({"Alex": "en_US", "Allison": "en_US", "Ava": "en_US"}, "Allison"),  # no Samantha
    ({"Alex": "en_US", "Daniel": "en_GB"}, None),                        # no US female voice
    ({}, None),                                                          # listing failed
])
def test_say_picks_an_american_female_voice_if_it_can(tmp_path, voices, expected):
    from follower.audio.announcer import installed_say_voices
    make_fake_say(tmp_path, voices)
    assert installed_say_voices(str(tmp_path / "say")) == voices
    ann = Announcer(["say"], say_command=str(tmp_path / "say")).start()
    ann.say("Tracking started")
    assert wait_for(lambda: ann.spoken)
    ann.close()
    said = (tmp_path / "said.txt").read_text().strip()
    if expected:
        assert said == f"-v {expected} Tracking started"
    else:
        assert said == "Tracking started" and "system voice" in ann.message


def test_mac_voice_listing_is_parsed(tmp_path):
    from follower.audio.announcer import installed_say_voices
    make_fake_say(tmp_path)
    assert installed_say_voices(str(tmp_path / "say"))["Grandma (English (US))"] == "en_US"
    assert installed_say_voices(str(tmp_path / "no-such-command")) == {}


@needs_espeak
def test_the_espeak_voice_is_female():
    """Median pitch of the announcement voice: an adult woman's (~165-255 Hz),
    not the default male voice's (~110 Hz)."""
    from follower.audio.announcer import ESPEAK_VOICE

    def median_pitch(voice):
        x, rate = tts.synthesize("Tracking started. Skeleton hidden.", voice=voice)
        x = x.astype(float)
        n, pitches = int(0.04 * rate), []
        for i in range(0, len(x) - n, n // 2):
            frame = x[i:i + n] - x[i:i + n].mean()
            if np.sqrt(np.mean(frame ** 2)) < 0.1 * np.sqrt(np.mean(x ** 2)):
                continue
            ac = np.correlate(frame, frame, "full")[n - 1:]
            lo, hi = int(rate / 400), int(rate / 70)
            k = lo + int(np.argmax(ac[lo:hi]))
            if ac[k] > 0.4 * ac[0]:
                pitches.append(rate / k)
        return float(np.median(pitches))

    assert ESPEAK_VOICE.startswith("en-us")                  # American English
    assert 165 < median_pitch(ESPEAK_VOICE) < 255
    assert median_pitch("en-us") < 150
