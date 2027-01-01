"""Voice commands in the app: live capture next to the camera, recording and
exact replay, the no-microphone fallback, privacy of the saved files, and the
on-screen hints. Uses fake cameras / microphones (no hardware needed)."""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mediapipe")

from follower.audio.listener import VoiceListener, VoiceState  # noqa: E402
from follower.logic import ActionKind as K, AudioFile, AudioFileWriter, FrameResult, \
    GestureOption, GesturePhase, Gesture, LandmarkFileWriter, Status, VoiceCommand, \
    command_record, level_record, rejected_record  # noqa: E402
from follower.vision import app, capture, drawing  # noqa: E402
from follower.vision.detector import Detection  # noqa: E402
from follower.vision.outputs import SessionOutputs  # noqa: E402
from follower.vision.voice_feed import LiveVoice, RecordedVoiceFeed  # noqa: E402
from tests import speech  # noqa: E402
from tests.fake_audio import FakeSoundDevice  # noqa: E402
from tests.landmarks import make_pose  # noqa: E402
from tests.test_vision import ScriptedDetector, fake_camera  # noqa: E402

pytestmark = pytest.mark.vision
STOP, START, HIDE = VoiceCommand.STOP_FOLLOWING, VoiceCommand.START_FOLLOWING, \
    VoiceCommand.HIDE_SKELETON
_ACTION_LINE = re.compile(r"^(\d\d):(\d\d\.\d{3})\s+([A-Z_]+)\s+(.*)$")


def action_lines(path):
    return [m.groups() for line in path.read_text().splitlines()
            if (m := _ACTION_LINE.match(line)) and m[3] != "END"]


# ---- the live clock rule -----------------------------------------------------------
class StubListener:
    def __init__(self, records):
        self.records = list(records)
        self.state, self.message, self.active = VoiceState.LISTENING, "listening on X", True

    def poll(self, until=float("inf")):
        out = [r for r in self.records if r.t <= until]
        self.records = self.records[len(out):]
        return out


def test_live_voice_puts_records_on_the_session_clock():
    """Monotonic stamps -> session time; only records stamped up to the frame's own
    capture time; records from before the session are dropped."""
    src = SimpleNamespace(t0=None, frame_clock=None)
    lis = StubListener([level_record(99.0, -40, False), command_record(100.5, STOP, -1),
                        command_record(101.0, HIDE, -1), command_record(101.2, START, -1),
                        level_record(107.0, -40, False)])
    feed = LiveVoice(lis, src)
    assert feed.poll(0.0) == []                        # no frame yet
    src.t0 = src.frame_clock = 100.0
    assert feed.poll(0.0) == []                        # the 99.0 record is before the session
    src.frame_clock = 101.0
    got = feed.poll(1.0)
    assert [(r.t, r.command) for r in got] == [(0.5, STOP), (1.0, HIDE)]
    assert feed.rest()[0].t == pytest.approx(1.2) and lis.records == []


def test_live_voice_keeps_late_records_after_the_previous_frame():
    """A record published after frame k was captured must replay on frame k+1,
    even if float rounding would make its session time equal frame k's."""
    src = SimpleNamespace(t0=100.0, frame_clock=100.5)
    lis = StubListener([])
    feed = LiveVoice(lis, src)
    feed.poll(0.5)
    lis.records = [command_record(100.5, STOP, -1)]    # same stamp as the previous frame
    src.frame_clock = 100.6
    [r] = feed.poll(0.6)
    assert 0.5 < r.t <= 0.6


# ---- no microphone: gestures only, nothing breaks -----------------------------------------
def test_live_session_without_a_microphone_runs_on_gestures(tmp_path, monkeypatch, capsys):
    """conftest.py gives the app an audio system with no microphone."""
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(20))
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([]))
    assert app.main(["--record", "s", "--outputs", str(tmp_path), "--no-display"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"Voice commands: off - (no microphone found|the speech recognizer is "
                     r"not installed)", out), out
    files = sorted(p.name for p in (tmp_path / "s").iterdir())
    assert files == ["s.actions.txt", "s.landmarks.jsonl", "s.mp4"]       # no empty audio file
    assert "voice       off (no voice capture)" in (tmp_path / "s" / "s.actions.txt").read_text()


def test_broken_audio_library_does_not_stop_the_camera(monkeypatch, capsys):
    class Exploding:
        def __init__(self, **kw):
            raise OSError("PortAudio library not found")

    monkeypatch.setattr(app, "VoiceListener", Exploding)
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(5))
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([]))
    assert app.main(["--no-display"]) == 0
    assert "Voice commands off: PortAudio library not found" in capsys.readouterr().err


def test_no_voice_flag_never_opens_the_microphone(monkeypatch):
    monkeypatch.setattr(app, "VoiceListener", lambda **kw: pytest.fail("must not listen"))
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(3))
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([]))
    assert app.main(["--no-display", "--no-voice"]) == 0


def test_microphone_options_reach_the_listener(monkeypatch):
    seen = {}

    def factory(**kw):
        seen.update(kw)
        return VoiceListener(backend=FakeSoundDevice(no_devices=True), **kw)

    monkeypatch.setattr(app, "VoiceListener", factory)
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(3))
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([]))
    assert app.main(["--no-display", "--mic", "USB", "--voice-threshold", "-2.5"]) == 0
    assert seen == {"device": "USB", "min_score": -2.5}


def test_list_mics(monkeypatch, capsys):
    monkeypatch.setattr(app, "list_microphones", lambda: [
        {"index": 0, "name": "Built-in", "default": True}, {"index": 3, "name": "USB",
                                                             "default": False}])
    assert app.main(["--list-mics"]) == 0
    assert capsys.readouterr().out.splitlines() == ["  0  Built-in  (default)", "  3  USB"]


# ---- live voice: record, then replay exactly -----------------------------------------------
@pytest.mark.audio
def test_record_with_voice_and_replay_reproduces_it_exactly(tmp_path, monkeypatch, capsys):
    """Real listener + recognizer on a fake microphone saying commands while a
    fake camera runs; the saved landmarks + audio metadata replay to the very
    same action log. Saved files hold no device name and no audio."""
    pytest.importorskip("pocketsphinx")
    if not speech.available():
        pytest.skip("needs espeakng-loader")
    x, _ = speech.build_stream([(0.4, "hide skeleton"), (2.0, "good morning"),
                                (3.4, "stop following"), (5.0, "start following")], tail=3)
    mic_name = "Alice's AirPods"                       # device names can name people
    monkeypatch.setattr(app, "VoiceListener", lambda **kw: VoiceListener(
        backend=FakeSoundDevice(x, name=mic_name), **kw))
    n = int(7.5 * 30)
    pose = make_pose()
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(n, size=(320, 240)))
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([(pose, [])] * n))
    assert app.main(["--record", "v", "--outputs", str(tmp_path), "--no-display"]) == 0
    out = capsys.readouterr().out
    assert f"Voice commands: listening on {mic_name}" in out       # console only
    folder = tmp_path / "v"
    assert sorted(p.name for p in folder.iterdir()) == \
        ["v.actions.txt", "v.audio.jsonl", "v.landmarks.jsonl", "v.mp4"]

    live = action_lines(folder / "v.actions.txt")
    kinds = [k for _, _, k, _ in live]
    assert kinds == ["START", "PERSON_FOUND", "VOICE_COMMAND", "POSE_DIAGRAM_HIDDEN",
                     "VOICE_COMMAND", "FOLLOWING_STOPPED", "VOICE_COMMAND",
                     "FOLLOWING_RESUMED", "PERSON_FOUND"], live

    audio = AudioFile(folder / "v.audio.jsonl")
    recs = list(audio.records())
    assert [r.command for r in recs if r.type == "command"] == [HIDE, STOP, START]
    assert [r.type for r in recs].count("rejected") == 1            # "good morning"
    for f in folder.iterdir():
        if f.suffix != ".mp4":
            assert mic_name not in f.read_text(), f.name
    assert audio.header["kind"] == "microphone" and "no audio" in audio.header["contains"]

    assert app.main(["--video", str(folder / "v.landmarks.jsonl"), "--outputs",
                     str(tmp_path / "replay"), "--no-display"]) == 0
    replay = action_lines(tmp_path / "replay" / "v" / "v.replay.actions.txt")
    assert replay == live
    assert "voice       recorded (v.audio.jsonl)" in \
        (tmp_path / "replay" / "v" / "v.replay.actions.txt").read_text()


# ---- replaying recorded voice ------------------------------------------------------------
def test_landmark_replay_picks_up_its_audio_file(tmp_path):
    pose = make_pose()
    with LandmarkFileWriter(tmp_path / "r.landmarks.jsonl", source="t", kind="synthetic",
                            width=320, height=240, fps=10) as w:
        for i in range(30):
            w.write(i, i / 10, pose, [])
    with AudioFileWriter(tmp_path / "r.audio.jsonl", source="t", kind="synthetic",
                         window=0.25) as w:
        w.write_all([level_record(0.5, -30, True), rejected_record(0.6, 1.0),
                     command_record(1.05, STOP, -1.5), command_record(2.0, START, -1.5),
                     command_record(9.0, HIDE, -1.5)])            # after the last frame
    with capture.open_replay(tmp_path / "r.landmarks.jsonl") as src:
        assert src.audio is not None
        s = app.run_source(src, display=False)
    assert isinstance(s.voice, RecordedVoiceFeed)
    assert [(round(t, 3), f) for t, f in s.toggles] == [(1.1, False), (2.0, True)]
    assert s.log.kinds()[2:6] == [K.VOICE_COMMAND, K.STOPPED, K.VOICE_COMMAND, K.RESUMED]


def test_session_outputs_write_no_audio_file_without_records(tmp_path):
    src = SimpleNamespace(name="camera 0", kind="camera", width=320, height=240, fps=30,
                          mirror=True)
    outs = SessionOutputs(tmp_path, "s", src, audio={"window": 0.25})
    outs.write_audio([])
    log = app.ActionLog()
    log.finish(0.0)
    assert [p.name for p in outs.close(log, {})] == ["s.actions.txt"]
    outs = SessionOutputs(tmp_path / "b", "s", src, audio={"window": 0.25})
    outs.write_audio([level_record(0.25, -20, False)])
    files = outs.close(log, {})
    assert [p.name for p in files] == ["s.audio.jsonl", "s.actions.txt"]
    header = json.loads(files[0].read_text().splitlines()[0])
    assert header["records"] == 1 and header["source"] == "microphone (with camera 0)"


# ---- drawing -----------------------------------------------------------------------
class StubFeed:
    def __init__(self, active=True, level_db=-20.0, speech_=True, note=""):
        self.active, self.level_db, self.speech = active, level_db, speech_
        self.label, self.status, self._note = "MIC", "listening on X", note

    def note(self, t):
        return self._note


def following_result(**kw):
    opts = [GestureOption("stop", (Gesture.PALM, Gesture.FIST), GesturePhase.ARMED, 0.0),
            GestureOption("toggle_drawing", (Gesture.FIST, Gesture.SCISSORS),
                          GesturePhase.ARMED, 0.0)]
    return FrameResult(following=True, status=Status.FOLLOWING, options=opts, **kw)


def test_voice_hint_lists_what_can_be_said_now():
    assert drawing.voice_hint(following_result()) == \
        'Or say "stop following" / "hide skeleton"'
    assert drawing.voice_hint(following_result(show_skeleton=False)) == \
        'Or say "stop following" / "show skeleton"'
    assert drawing.voice_hint(FrameResult(following=False, status=Status.STOPPED)) == \
        'Or say "start following"'


def test_render_draws_the_hint_and_the_microphone_indicator():
    blank = np.zeros((360, 640, 3), np.uint8)
    r = following_result()
    plain = drawing.render(blank.copy(), Detection(), r)
    with_voice = drawing.render(blank.copy(), Detection(), r, voice=StubFeed(note="not a command"))
    header_row = slice(47, 55)          # the 3rd header line: the hint (empty without voice)
    assert not plain[header_row].any() and with_voice[header_row].any()
    corner = (slice(300, 360), slice(390, 640))
    assert not plain[corner].any() and with_voice[corner].any()
    meter = with_voice[330:342, 392:458]
    assert (meter == drawing.GREEN).all(axis=2).sum() > 100           # speech -> green bar
    off = drawing.render(blank.copy(), Detection(), r, voice=StubFeed(active=False))
    assert off[corner].any() and not (off[corner] == drawing.GREEN).all(axis=2).any()
    assert not off[header_row].any()                                  # no hint when off


# ---- --save-audio: the raw microphone audio, for debugging --------------------------------
@pytest.mark.audio
def test_save_audio_writes_the_microphone_audio_lined_up_with_the_video(tmp_path, monkeypatch,
                                                                        capsys):
    pytest.importorskip("pocketsphinx")
    sf = pytest.importorskip("soundfile")
    if not speech.available():
        pytest.skip("needs espeakng-loader")
    x, _ = speech.build_stream([(0.8, "hide skeleton"), (3.0, "stop following")], tail=3)
    mic = FakeSoundDevice(x)
    monkeypatch.setattr(app, "VoiceListener", lambda **kw: VoiceListener(backend=mic, **kw))
    n = int(5.5 * 30)
    cam = fake_camera(n, size=(320, 240))
    monkeypatch.setattr(app, "open_camera", lambda index: cam)
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([]))
    assert app.main(["--record", "a", "--outputs", str(tmp_path), "--no-display",
                     "--save-audio"]) == 0
    out = capsys.readouterr().out
    assert "Saving the microphone audio to a.mp3" in out and "share it with care" in out
    folder = tmp_path / "a"
    assert sorted(p.name for p in folder.iterdir()) == \
        ["a.actions.txt", "a.audio.jsonl", "a.landmarks.jsonl", "a.mp3", "a.mp4"]

    # sample 0 of the recording is the first video frame (to within a block)
    y, rate = sf.read(str(folder / "a.mp3"), dtype="float64")
    y *= 32768
    assert rate == 16000 and len(y) / rate > 5.0
    seg = y[16000:4 * 16000]
    offsets = range(0, 16000, 8)
    found = max(offsets, key=lambda o: np.dot(seg, x[16000 + o:16000 + o + len(seg)]))
    expected = (cam.t0 - (mic.stream_started - 0.1)) * 16000   # first block = the 0.1 s before it
    assert abs(found - expected) < 0.12 * 16000, (found, expected)

    # re-analysing the saved audio hears the same commands as the live session
    from follower.audio import analyze
    assert analyze.main([str(folder / "a.mp3"), "--write", str(tmp_path / "re.audio.jsonl")]) == 0
    live = [r.command for r in AudioFile(folder / "a.audio.jsonl").commands()]
    again = [r.command for r in AudioFile(tmp_path / "re.audio.jsonl").commands()]
    assert live == again == [HIDE, STOP]


def test_save_audio_without_a_microphone_saves_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(10))
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([]))
    assert app.main(["--record", "s", "--outputs", str(tmp_path), "--no-display",
                     "--save-audio", "wav"]) == 0
    assert "No microphone audio was recorded" in capsys.readouterr().out
    assert sorted(p.name for p in (tmp_path / "s").iterdir()) == \
        ["s.actions.txt", "s.landmarks.jsonl", "s.mp4"]


@pytest.mark.parametrize("argv, message", [
    (["--save-audio"], "only works together with --record"),
    (["--record", "x", "--save-audio", "--no-voice"], "needs the microphone"),
    (["--record", "x", "--save-audio", "ogg"], "invalid choice"),
])
def test_save_audio_argument_checks(argv, message, capsys):
    with pytest.raises(SystemExit):
        app.main(argv)
    assert message in capsys.readouterr().err


# ---- spoken announcements -----------------------------------------------------------------
def test_gesture_changes_are_announced():
    from tests.fake_audio import RecordingAnnouncer
    from tests.test_vision import scripted_session
    script = scripted_session()
    ann = RecordingAnnouncer()
    s = app.run_source(fake_camera(len(script)), display=False, announcer=ann,
                       detector_factory=lambda: ScriptedDetector(script))
    assert [f for _, f in s.toggles] == [False, True]
    assert ann.said == ["Tracking stopped", "Tracking started"]


def test_live_sessions_announce_and_replays_dont(tmp_path, monkeypatch):
    from tests.fake_audio import RecordingAnnouncer
    made = []
    monkeypatch.setattr(app, "Announcer", lambda **kw: made.append(RecordingAnnouncer(**kw))
                        or made[-1])
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(3))
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([]))
    assert app.main(["--no-display"]) == 0
    assert len(made) == 1 and made[0].closed and made[0].on_play is not None
    assert app.main(["--no-display", "--no-announce"]) == 0
    assert len(made) == 1
    scen = tmp_path / "r.landmarks.jsonl"
    with LandmarkFileWriter(scen, source="t", kind="synthetic", width=32, height=24, fps=10) as w:
        w.write(0, 0.0, None, [])
    assert app.main(["--video", str(scen), "--no-display", "--no-save"]) == 0
    assert len(made) == 1


REPLY_AFTER = 0.4           # s - shorter than the speech detector's 0.45 s end-of-speech wait


@pytest.mark.audio
def test_the_app_does_not_hear_its_own_announcements(tmp_path, monkeypatch, capsys):
    """The microphone hears the speaker (echo). Saying "hide skeleton" makes the
    app say "Skeleton hidden"; "show skeleton" said 0.4 s after that ends (a
    quick reply) must still be recognised. Without muting the microphone during
    the announcement the two usually run together into one utterance, which is
    rejected: measured with this setup, the reply was recognised 6 times in 6
    with muting and 1 in 6 without (so that isn't a test - it would be flaky)."""
    pytest.importorskip("pocketsphinx")
    if not speech.available():
        pytest.skip("needs espeakng-loader")
    from follower.audio.announcer import Announcer

    reply = speech.speak("show skeleton")

    class Room(FakeSoundDevice):
        """Mic + speaker in one room; the user replies 0.4 s after the first announcement."""

        def OutputStream(self, **kw):                                      # noqa: N802
            stream = super().OutputStream(**kw)
            write = stream.write

            def write_then_reply(x):
                write(x)                                   # returns when playback has ended
                if len(self.played) == 1:
                    with self.lock:
                        at = self.position + int(REPLY_AFTER * 16000)
                        need = at + len(reply) + 3 * 16000
                        if len(self.buffer) < need:
                            self.buffer = np.concatenate([self.buffer,
                                                          np.zeros(need - len(self.buffer))])
                        self.buffer[at:at + len(reply)] += reply

            stream.write = write_then_reply
            return stream

    x, _ = speech.build_stream([(1.0, "hide skeleton")], tail=6)
    mic = Room(x, echo=True)
    monkeypatch.setattr(app, "VoiceListener", lambda **kw: VoiceListener(backend=mic, **kw))
    monkeypatch.setattr(app, "Announcer", lambda **kw: Announcer(["espeak"], backend=mic, **kw))
    n = int((len(mic.buffer) / 16000 + 1.5) * 30)
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(n, size=(320, 240)))
    pose = make_pose()
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector([(pose, [])] * n))
    assert app.main(["--record", "e", "--outputs", str(tmp_path), "--no-display"]) == 0
    out = capsys.readouterr().out
    assert "Announcements: speaking with espeak-ng (en-us+f2) on Speakers" in out
    kinds = [k for _, _, k, _ in action_lines(tmp_path / "e" / "e.actions.txt")]
    assert kinds[2:] == ["VOICE_COMMAND", "POSE_DIAGRAM_HIDDEN",
                         "VOICE_COMMAND", "POSE_DIAGRAM_SHOWN"], kinds
    assert len(mic.played) == 2                         # "Skeleton hidden", "Skeleton shown"
    assert not [r for r in AudioFile(tmp_path / "e" / "e.audio.jsonl").records()
                if r.type == "rejected"]                # the echo was never even judged


# ---- thumbs up: mute / unmute the microphone ------------------------------------------------
@pytest.mark.audio
def test_thumbs_up_mutes_the_microphone_in_a_live_session(tmp_path, monkeypatch, capsys):
    """Thumbs up (3 s) mutes: "stop following" said then is not heard, and the saved
    audio is silent; thumbs up again unmutes: "hide skeleton" then works."""
    pytest.importorskip("pocketsphinx")
    sf = pytest.importorskip("soundfile")
    if not speech.available():
        pytest.skip("needs espeakng-loader")
    from tests.fake_audio import RecordingAnnouncer
    from tests.landmarks import make_hand
    from follower.logic import Gesture
    mic = FakeSoundDevice(np.zeros(16000))
    monkeypatch.setattr(app, "VoiceListener", lambda **kw: VoiceListener(backend=mic, **kw))
    # the user reacts to what the app says: 1 s after "Microphone muted" they say
    # "stop following" (unheard), 1 s after "Microphone unmuted", "hide skeleton"
    replies = {"Microphone muted": speech.speak("stop following"),
               "Microphone unmuted": speech.speak("hide skeleton")}

    class User(RecordingAnnouncer):
        def say(self, text):
            super().say(text)
            if text in replies:
                with mic.lock:
                    at = mic.position + 16000
                    need = at + len(replies[text])
                    if len(mic.buffer) < need:
                        mic.buffer = np.concatenate([mic.buffer,
                                                     np.zeros(need - len(mic.buffer))])
                    mic.buffer[at:need] += replies[text]

    made = []
    monkeypatch.setattr(app, "Announcer", lambda **kw: made.append(User(**kw)) or made[-1])
    up = make_pose(arms_up=True)
    thumb = [make_hand(Gesture.THUMBS_UP, up[16].x, up[16].y, size=0.12)]
    script = ([(up, [])] * 30 + [(up, thumb)] * 130 +       # mute (3 s into the hold)
              [(up, [])] * 120 + [(up, thumb)] * 130 +      # unmute
              [(up, [])] * 150)
    monkeypatch.setattr(app, "open_camera", lambda index: fake_camera(len(script),
                                                                      size=(320, 240)))
    monkeypatch.setattr(app, "MediaPipeDetector", lambda: ScriptedDetector(script))
    assert app.main(["--record", "m", "--outputs", str(tmp_path), "--no-display",
                     "--save-audio", "flac"]) == 0
    out = capsys.readouterr().out
    assert "MICROPHONE MUTED" in out and "MICROPHONE UNMUTED" in out
    live = action_lines(tmp_path / "m" / "m.actions.txt")
    kinds = [k for _, _, k, _ in live]
    assert [k for k in kinds if k not in ("GESTURE_STARTED", "HANDS_LOWERED")] == \
        ["START", "PERSON_FOUND", "MICROPHONE_MUTED", "MICROPHONE_UNMUTED",
         "VOICE_COMMAND", "POSE_DIAGRAM_HIDDEN"], kinds          # "stop following" unheard
    assert made[0].said == ["Microphone muted", "Microphone unmuted", "Skeleton hidden"]
    # the saved audio is silent exactly while muted - "stop following" isn't in it
    muted_at, unmuted_at = (float(m) * 60 + float(s) for m, s, k, _ in live
                            if k in ("MICROPHONE_MUTED", "MICROPHONE_UNMUTED"))
    y, rate = sf.read(str(tmp_path / "m" / "m.flac"), dtype="int16")
    assert not y[int((muted_at + 0.2) * rate):int((unmuted_at - 0.2) * rate)].any()
    assert np.abs(y[int((unmuted_at + 0.3) * rate):]).max() > 1000        # "hide skeleton"
    # and the recording replays to the same actions (mute included)
    assert app.main(["--video", str(tmp_path / "m" / "m.landmarks.jsonl"), "--outputs",
                     str(tmp_path / "r"), "--no-display"]) == 0
    assert action_lines(tmp_path / "r" / "m" / "m.replay.actions.txt") == live


def mute_option():
    return GestureOption("mute", (Gesture.THUMBS_UP,), GesturePhase.ARMED, 0.0)


def test_header_offers_the_thumbs_up_only_with_a_microphone():
    r = following_result()
    r.options.append(mute_option())
    assert drawing.header_lines(r) == drawing.header_lines(following_result())    # no mic
    assert drawing.header_lines(r, mic=True)[-1] == "Hold thumbs up to MUTE the microphone"
    r.mic_muted = True
    assert drawing.header_lines(r, mic=True)[-1] == "Hold thumbs up to UNMUTE the microphone"
    assert drawing.voice_hint(r) == ""                         # nothing can be said while muted


def test_muted_microphone_indicator():
    blank = np.zeros((360, 640, 3), np.uint8)
    r = following_result(mic_muted=True)
    r.options.append(mute_option())
    img = drawing.render(blank.copy(), Detection(), r, voice=StubFeed())
    corner = img[300:360, 390:640]
    assert (corner == drawing.RED).all(axis=2).sum() > 50          # "MIC MUTED" in red
    assert not (corner == drawing.GREEN).all(axis=2).any()         # no level meter
    assert not img[67:75].any()                                    # no "Or say ..." line


def test_a_thumbs_up_hold_shows_progress_only_with_a_microphone():
    r = following_result()
    r.options.append(GestureOption("mute", (Gesture.THUMBS_UP,), GesturePhase.HOLDING, 1.5))
    blank = np.zeros((360, 640, 3), np.uint8)
    bar = (slice(360 - 28, 360 - 14), slice(12, 312))
    without = drawing.render(blank.copy(), Detection(), r)
    with_mic = drawing.render(blank.copy(), Detection(), r, voice=StubFeed())
    assert not (without[bar] == drawing.ORANGE).all(axis=2).any()
    assert (with_mic[bar] == drawing.ORANGE).all(axis=2).mean() > 0.4
