"""Voice commands in the pure logic: the vocabulary, how commands change the
follow state (alone and together with gestures), the replay timing rule, and
the action log. No audio libraries needed."""
import pytest

from follower.logic import ActionKind as K, ActionLog, Gesture, GesturePhase, GestureToggle, \
    PoseFollower, RecordedVoice, Settings, Status, VoiceCommand, format_report, \
    useful_commands
from follower.logic.audio_file import command_record
from tests.landmarks import hands_at_wrists, make_pose

F, P, S = Gesture.FIST, Gesture.PALM, Gesture.SCISSORS
START, STOP = VoiceCommand.START_FOLLOWING, VoiceCommand.STOP_FOLLOWING
SHOW, HIDE = VoiceCommand.SHOW_SKELETON, VoiceCommand.HIDE_SKELETON
DT = 1 / 30


# ---- vocabulary -----------------------------------------------------------------
def test_the_four_phrases_and_their_actions():
    assert [c.phrase for c in VoiceCommand] == ["start following", "stop following",
                                                "show skeleton", "hide skeleton"]
    assert [c.action for c in VoiceCommand] == ["resume", "stop", "toggle_drawing",
                                                "toggle_drawing"]
    assert STOP.key == "stop_following" and VoiceCommand.from_key("stop_following") is STOP


def test_from_phrase_is_exact_apart_from_case_and_spacing():
    assert VoiceCommand.from_phrase("  Stop   FOLLOWING ") is STOP
    for text in ("stop", "stop following me", "please stop following", "", "[unk]"):
        assert VoiceCommand.from_phrase(text) is None
    with pytest.raises(ValueError):
        VoiceCommand.from_key("self_destruct")


def test_useful_commands_for_the_on_screen_hint():
    assert useful_commands(True, True) == [STOP, HIDE]
    assert useful_commands(True, False) == [STOP, SHOW]
    assert useful_commands(False, True) == [START]


# ---- PoseFollower -------------------------------------------------------------------
def test_stop_and_start_following_by_voice():
    f = PoseFollower()
    pose = make_pose()
    r = f.update(pose, [], 0.0, voice=[STOP])
    assert r.status is Status.STOPPED and r.toggled and r.toggled_stop and not r.toggled_resume
    assert r.voice[0].applied and r.voiced("stop") and not r.voiced("resume")
    assert r.resume_target is None and "said \"stop following\"" in r.flash_text
    assert r.options[0].action == "resume"            # now only the resume gesture counts
    r = f.update(pose, [], DT, voice=[START])
    assert r.following and r.toggled_resume and r.status is Status.FOLLOWING
    assert r.resume_target is None                    # nobody to lock onto: whoever is in view


def test_a_command_asking_for_the_current_state_changes_nothing():
    f = PoseFollower()
    r = f.update(make_pose(), [], 0.0, voice=[START, SHOW])
    assert [(o.command, o.applied, o.detail) for o in r.voice] == \
        [(START, False, "already following"), (SHOW, False, "already shown")]
    assert not (r.toggled or r.toggled_draw) and r.following and r.show_skeleton
    assert r.flash_text == 'Heard "show skeleton" - already shown'
    f.update(None, [], DT, voice=[STOP])
    r = f.update(None, [], 2 * DT, voice=[STOP])
    assert not r.voice[0].applied and r.voice[0].detail == "already stopped"


def test_show_and_hide_skeleton_say_which_state_is_wanted():
    f = PoseFollower()
    r = f.update(make_pose(), [], 0.0, voice=[HIDE])
    assert r.toggled_draw and not r.show_skeleton and not r.toggled
    assert r.flash_text == 'POSE DRAWING OFF (said "hide skeleton")'
    r = f.update(make_pose(), [], DT, voice=[HIDE])   # repeating it is harmless
    assert not r.toggled_draw and not r.show_skeleton
    r = f.update(make_pose(), [], 2 * DT, voice=[SHOW])
    assert r.toggled_draw and r.show_skeleton


def test_skeleton_commands_are_only_listened_for_while_following_a_person():
    """No pose diagram to show or hide - while stopped, or with nobody in view -
    means the skeleton commands are dropped: no change, no banner, not logged."""
    f, log = PoseFollower(), ActionLog()
    r = f.update(None, [], 0.0, voice=[HIDE])                 # following, nobody in view
    assert r.voice == [] and r.show_skeleton and not r.toggled_draw and r.flash_text is None
    log.observe(r, 0.0)
    log.observe(f.update(make_pose(), [], DT, voice=[STOP]), DT)
    for i, cmd in enumerate([HIDE, SHOW, HIDE], start=2):     # stopped (person in view)
        r = f.update(make_pose(), [], i * DT, voice=[cmd])
        assert r.voice == [] and r.show_skeleton and not r.toggled_draw
        log.observe(r, i * DT)
    r = f.update(make_pose(), [], 5 * DT, voice=[START, HIDE])   # resumed: listened for again
    assert [o.command for o in r.voice] == [START, HIDE] and not r.show_skeleton
    log.observe(r, 5 * DT)
    log.finish()
    assert log.kinds().count(K.VOICE_COMMAND) == 3                # stop, start, hide


def test_the_hint_offers_skeleton_commands_only_with_a_person_in_view():
    assert useful_commands(True, True, person_in_view=False) == [STOP]


def test_several_commands_on_one_frame_apply_in_order():
    f = PoseFollower()
    r = f.update(make_pose(), [], 0.0, voice=[STOP, START, HIDE])
    assert [o.applied for o in r.voice] == [True, True, True]
    assert r.following and r.toggled_stop and r.toggled_resume and not r.show_skeleton
    r = f.update(make_pose(), [], DT, voice=[STOP, SHOW])        # stopped first: SHOW dropped
    assert [o.command for o in r.voice] == [STOP] and not r.show_skeleton


def test_records_with_a_command_attribute_are_accepted():
    f = PoseFollower()
    r = f.update(None, [], 0.0, voice=[command_record(0.0, STOP, -1.5)])
    assert not r.following


def test_voice_comes_before_the_gestures_of_the_same_frame():
    """'stop following' on a frame where the stop gesture would complete: the
    voice stops it, the gesture is no longer listened for - one stop, not two."""
    s = Settings(hold_seconds=0.0, hold_confirm=0.0, label_confirm_frames=1,
                 label_confirm_seconds=0.0, release_seconds=0.0)
    f = PoseFollower(s)
    pose = make_pose(arms_up=True)
    r = f.update(pose, hands_at_wrists(pose, F, P), 0.0, voice=[STOP])
    assert not r.following and r.voiced("stop")
    log = ActionLog(s)
    log.observe(r, 0.0)
    assert log.kinds().count(K.STOPPED) == 1


def test_voice_resume_while_the_resume_gesture_is_half_held():
    f = PoseFollower()
    pose = make_pose(arms_up=True)
    f.update(None, [], 0.0, voice=[STOP])
    t = DT
    for _ in range(30):                                  # 1 s of open palm + scissors
        r = f.update(pose, hands_at_wrists(pose, P, S), t)
        t += DT
    assert r.options[0].phase is GesturePhase.HOLDING
    r = f.update(pose, hands_at_wrists(pose, P, S), t, voice=[START])
    assert r.following and r.voiced("resume")
    assert {o.action for o in r.options} == {"stop", "toggle_drawing", "mute"}   # no resume


def test_hide_said_during_the_show_hide_hold_finishes_that_hold():
    """Without this the gesture would complete a moment later and show it again."""
    f = PoseFollower()
    pose = make_pose(arms_up=True)
    hands = hands_at_wrists(pose, F, S)
    t = 0.0
    for _ in range(45):                                  # 1.5 s of fist + scissors
        r = f.update(pose, hands, t)
        t += DT
    assert r.options[1].phase is GesturePhase.HOLDING and r.show_skeleton
    r = f.update(pose, hands, t, voice=[HIDE])
    assert not r.show_skeleton and r.options[1].phase is GesturePhase.WAIT_RELEASE
    for _ in range(150):                                 # keep holding 5 s: nothing more
        t += DT
        r = f.update(pose, hands, t)
        assert not r.toggled_draw and not r.show_skeleton
    for _ in range(30):                                  # lower the hands: re-armed
        t += DT
        r = f.update(pose, [], t)
    assert r.options[1].phase is GesturePhase.ARMED


def test_a_command_that_changes_nothing_leaves_a_gesture_hold_alone():
    f = PoseFollower()
    pose = make_pose(arms_up=True)
    hands = hands_at_wrists(pose, F, S)
    t, fired = 0.0, []
    for i in range(120):                                 # 4 s hold; "show skeleton" at 1.5 s
        r = f.update(pose, hands, t, voice=[SHOW] if i == 45 else [])
        fired += [t] if r.toggled_draw else []
        t += DT
    assert len(fired) == 1 and not r.show_skeleton        # the gesture still hid it


def test_consume_only_affects_a_hold_in_progress():
    g = GestureToggle((F, S))
    g.consume()
    assert g.phase is GesturePhase.ARMED
    g.update([F, S], 0.0)
    g.consume()
    assert g.phase is GesturePhase.WAIT_RELEASE and g.hold_started is None


def test_non_commands_are_rejected():
    with pytest.raises(TypeError):
        PoseFollower().update(None, [], 0.0, voice=["stop following"])


# ---- replay timing rule ----------------------------------------------------------
def test_recorded_voice_applies_each_command_on_the_first_frame_at_or_after_it():
    recs = [command_record(t, STOP, -1.0) for t in (0.0, 0.5, 0.5, 1.0001)]
    v = RecordedVoice(recs)
    assert v.poll(0.0) == recs[:1]
    assert v.poll(0.4) == []
    assert v.poll(0.5) == recs[1:3]
    assert v.poll(1.0) == []
    assert v.remaining() == recs[3:] and v.poll(99) == []


# ---- action log ---------------------------------------------------------------------
def run_log(script, settings=None):
    """script: list of voice-command lists per frame (person always in view)."""
    f, log = PoseFollower(settings or Settings()), ActionLog(settings or Settings())
    for i, voice in enumerate(script):
        log.observe(f.update(make_pose(), [], i * DT, voice=voice), i * DT)
    log.finish()
    return log


def test_action_log_records_heard_commands_and_their_effects():
    log = run_log([[]] * 15 + [[HIDE], [], [STOP], [STOP], [START], [SHOW], []])
    assert log.kinds() == [K.START, K.PERSON_FOUND,
                           K.VOICE_COMMAND, K.DRAWING_HIDDEN,
                           K.VOICE_COMMAND, K.STOPPED,
                           K.VOICE_COMMAND,                       # already stopped
                           K.VOICE_COMMAND, K.RESUMED,
                           K.VOICE_COMMAND, K.DRAWING_SHOWN, K.END]
    msgs = [a.message for a in log.actions]
    assert 'Heard "stop following" - already stopped, nothing changed' in msgs
    assert 'FOLLOWING STOPPED - voice command "stop following"' in msgs
    assert not any("held for" in m for m in msgs)                # not attributed to a gesture
    sm = log.summary()
    assert (sm["stops"], sm["resumes"], sm["drawing_toggles"]) == (1, 1, 2)
    assert (sm["voice_commands"], sm["voice_commands_applied"]) == (5, 4)


def test_report_has_the_voice_rules_and_counts():
    text = format_report(run_log([[STOP], [STOP]]), {"source": "x", "voice": "microphone"})
    assert 'voice rules "stop following" = stop; "start following" = resume' in text
    assert "voice       microphone" in text
    assert "voice commands      2 heard, 1 acted on" in text
