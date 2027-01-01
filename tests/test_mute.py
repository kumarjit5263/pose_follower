"""The thumbs up (one hand, held 3 s) mutes / unmutes the microphone - pure logic:
the follow state, what is logged and announced, and that nothing is heard while
muted."""
from follower.logic import ActionKind as K, ActionLog, Gesture, GesturePhase, PoseFollower, \
    Settings, Status, VoiceCommand, announcements, format_report
from tests.landmarks import hands_at_wrists, make_hand, make_pose

T, F, P = Gesture.THUMBS_UP, Gesture.FIST, Gesture.PALM
DT = 1 / 30
STOP, HIDE = VoiceCommand.STOP_FOLLOWING, VoiceCommand.HIDE_SKELETON


def thumbs_up(pose):
    """A thumbs up on the person's right hand (the other hand down)."""
    wx, wy = pose[16].x, pose[16].y
    return [make_hand(T, wx, wy, size=0.12)]


class Session:
    """Feeds frames to a PoseFollower + ActionLog, collecting announcements."""

    def __init__(self, settings=None):
        self.f = PoseFollower(settings or Settings())
        self.log = ActionLog(settings or Settings())
        self.t = 0.0
        self.said = []

    def run(self, seconds, pose=None, hands=(), voice=()):
        r = None
        for i in range(round(seconds / DT)):
            r = self.f.update(pose, list(hands), self.t, voice=voice if i == 0 else ())
            self.log.observe(r, self.t)
            self.said += announcements(r)
            self.t += DT
        return r


def test_hold_thumbs_up_to_mute_then_again_to_unmute():
    s, pose = Session(), make_pose(arms_up=True)
    r = s.run(1.0, pose)
    assert not r.mic_muted and [o.action for o in r.options] == ["stop", "toggle_drawing", "mute"]
    r = s.run(2.0, pose, thumbs_up(pose))
    assert not r.mic_muted and r.options[2].phase is GesturePhase.HOLDING     # too early
    r = s.run(1.5, pose, thumbs_up(pose))
    assert r.mic_muted and r.options[2].phase is GesturePhase.WAIT_RELEASE
    r = s.run(3.0, pose, thumbs_up(pose))                 # keeps holding: no flip back
    assert r.mic_muted
    s.run(1.0, pose)                                       # lower the hand
    r = s.run(3.5, pose, thumbs_up(pose))                  # and again: unmuted
    assert not r.mic_muted and r.following and r.show_skeleton   # nothing else changed
    s.log.finish()
    kinds = s.log.kinds()
    assert kinds.count(K.MIC_MUTED) == 1 and kinds.count(K.MIC_UNMUTED) == 1
    assert kinds.index(K.MIC_MUTED) < kinds.index(K.HANDS_LOWERED) < kinds.index(K.MIC_UNMUTED)
    started = [a.message for a in s.log.actions if a.kind is K.GESTURE_STARTED]
    assert started == ["Thumbs up detected - holding to mute the microphone (needs 3 s)",
                       "Thumbs up detected - holding to unmute the microphone (needs 3 s)"]
    assert s.said == ["Microphone muted", "Microphone unmuted"]
    sm = s.log.summary()
    assert (sm["mic_mutes"], sm["mic_unmutes"], sm["stops"], sm["drawing_toggles"]) == (1, 1, 0, 0)


def test_nothing_is_heard_while_muted():
    s, pose = Session(), make_pose(arms_up=True)
    s.run(3.6, pose, thumbs_up(pose))
    r = s.run(DT, pose, voice=[STOP])
    assert r.mic_muted and r.voice == [] and r.following          # "stop following" unheard
    r = s.run(DT, pose, voice=[HIDE])
    assert r.voice == [] and r.show_skeleton
    assert r.flash_text is None or "STOP" not in r.flash_text


def test_mute_works_while_stopped_too_with_anyone_s_hand():
    s, pose = Session(), make_pose(arms_up=True)
    s.run(DT, pose, voice=[STOP])
    stranger = make_hand(T, 0.9, 0.3)                      # nowhere near the person
    r = s.run(3.6, pose, [stranger])
    assert r.status is Status.STOPPED and r.mic_muted
    assert [o.action for o in r.options] == ["resume", "mute"]


def test_while_following_only_the_followed_persons_thumbs_up_counts():
    s, pose = Session(), make_pose(x=0.2, shoulder_w=0.1, arms_up=True)
    r = s.run(4.0, pose, [make_hand(T, 0.9, 0.2, size=0.05)])   # > 3 shoulder widths away
    assert not r.mic_muted
    r = s.run(4.0, pose, thumbs_up(pose))
    assert r.mic_muted


def test_other_gestures_still_work_while_muted():
    s, pose = Session(), make_pose(arms_up=True)
    s.run(3.6, pose, thumbs_up(pose))
    s.run(1.0, pose)
    r = s.run(3.6, pose, hands_at_wrists(pose, F, P))      # the stop gesture
    assert r.status is Status.STOPPED and r.mic_muted


def test_a_thumbs_up_alongside_a_two_handed_gesture_does_not_block_it():
    """Thumbs up is one hand; the two-handed gestures need both hands - a thumbs up
    with a fist on the other hand is just a thumbs up."""
    s, pose = Session(), make_pose(arms_up=True)
    (lx, ly) = pose[15].x, pose[15].y
    r = s.run(3.6, pose, thumbs_up(pose) + [make_hand(F, lx, ly, size=0.12)])
    assert r.mic_muted and r.following


def test_the_gesture_can_be_switched_off():
    """``mute_gesture=None``: the thumbs up is not listened for."""
    s, pose = Session(Settings(mute_gesture=None)), make_pose(arms_up=True)
    r = s.run(4.0, pose, thumbs_up(pose))
    assert not r.mic_muted and "mute" not in [o.action for o in r.options]
    s.log.finish()
    assert "thumbs up" not in format_report(s.log, {})


def test_report_lists_the_mute_rule_and_counts():
    s, pose = Session(), make_pose(arms_up=True)
    s.run(3.6, pose, thumbs_up(pose))
    s.log.finish()
    text = format_report(s.log, {})
    assert "thumbs up (one hand, 3 s) = mute / unmute the microphone" in text
    assert "MICROPHONE_MUTED    MICROPHONE MUTED - thumbs up held for 3 s" in text
    assert "microphone          muted 1x, unmuted 0x" in text
