"""What the app says out loud when tracking or the pose diagram changes (pure).

The phrases were chosen so the app's own voice, picked up by the microphone,
can't pass for a command: spoken by the announcement voice, none came close to
being accepted as one (tests/test_announcer.py checks this), while phrasings
like "Capture started" came close. (The listener also ignores the microphone
while an announcement plays.)
"""
from typing import List

TRACKING_STARTED = "Tracking started"
TRACKING_STOPPED = "Tracking stopped"
SKELETON_SHOWN = "Skeleton shown"
SKELETON_HIDDEN = "Skeleton hidden"
MIC_MUTED = "Microphone muted"
MIC_UNMUTED = "Microphone unmuted"
PHRASES = (TRACKING_STARTED, TRACKING_STOPPED, SKELETON_SHOWN, SKELETON_HIDDEN, MIC_MUTED,
           MIC_UNMUTED)


def announcements(result) -> List[str]:
    """What to say for one frame's ``FrameResult``: one phrase per change, whether
    a gesture or a voice command made it."""
    out = []
    if result.toggled_stop:
        out.append(TRACKING_STOPPED)
    if result.toggled_resume:
        out.append(TRACKING_STARTED)
    if result.toggled_draw:
        out.append(SKELETON_SHOWN if result.show_skeleton else SKELETON_HIDDEN)
    if result.toggled_mute:
        out.append(MIC_MUTED if result.mic_muted else MIC_UNMUTED)
    return out
