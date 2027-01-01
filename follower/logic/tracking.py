"""Follow state machine: which person we follow, which hands are theirs, and
the three gestures - stop, resume (locking onto the gesturer) and show / hide
the pose diagram - plus the equivalent voice commands.

Pure Python - the vision layer feeds it landmarks each frame and renders the
``FrameResult`` it returns.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Sequence, Tuple

from .config import DEFAULT_SETTINGS, Settings
from .gestures import Gesture, GesturePhase, GestureToggle, HandTracker, classify_hand, dist, \
    gesture_pair, hand_size
from .voice import SKELETON_COMMANDS, VoiceCommand, VoiceOutcome

# MediaPipe pose landmark indices
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_WRIST, RIGHT_WRIST = 15, 16

# How far the person who made the resume gesture may extend to the left / right
# of their two gesturing hands, in hand sizes (wrist -> middle knuckle, ~1/4 shoulder width).
# Vertically their region is the full frame height: people stand side by side,
# and the head (which the pose detector needs) may be far above low-held hands.
GESTURER_SIDE_MARGIN = 4.0


class Status(Enum):
    FOLLOWING = "following"     # following and the person is in view
    SEARCHING = "searching"     # following, but no person detected right now
    STOPPED = "stopped"         # stopped; waiting for the resume gesture


@dataclass(frozen=True)
class Region:
    """Axis-aligned box in normalised image coordinates."""
    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, x, y) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1


@dataclass(frozen=True)
class ResumeTarget:
    """The person who made the resume gesture: their hands and body region."""
    hands: Tuple[Tuple[float, float], ...]   # wrist positions of the two gesturing hands
    region: Region                           # where their head + body should be


@dataclass(frozen=True)
class GestureOption:
    """A two-handed gesture the user can currently perform, and its progress.

    ``action`` is ``"stop"``, ``"resume"``, ``"toggle_drawing"`` or ``"mute"``
    (one hand: ``pair`` has a single gesture).
    """
    action: str
    pair: Tuple[Gesture, ...]
    phase: GesturePhase
    hold_elapsed: float


@dataclass
class FrameResult:
    following: bool
    status: Status
    show_skeleton: bool = True                 # whether the pose diagram is drawn on the body
    toggled: bool = False                       # following flipped (stopped or resumed) now
    toggled_stop: bool = False
    toggled_resume: bool = False
    toggled_draw: bool = False                  # show_skeleton flipped now
    mic_muted: bool = False                     # the microphone is muted (thumbs up)
    toggled_mute: bool = False                  # mic_muted flipped now
    # (index into the frame's hand list, gesture) for hands that were counted
    hand_gestures: List[Tuple[int, Gesture]] = field(default_factory=list)
    flash_text: Optional[str] = None            # transient banner, if active
    # the gesture(s) the user can currently perform (stop + toggle-drawing while
    # following; resume while stopped; mute always), with their hold progress
    options: List[GestureOption] = field(default_factory=list)
    # on the frame following resumes: who made the gesture (to lock onto them)
    resume_target: Optional[ResumeTarget] = None
    # voice commands handled on this frame, in the order heard. The toggled_*
    # flags above include changes made by voice; ``voiced`` tells them apart.
    voice: List[VoiceOutcome] = field(default_factory=list)

    def voiced(self, action: str) -> bool:
        """Was ``action`` ('stop' / 'resume' / 'toggle_drawing') done by voice on this frame?"""
        return any(o.applied and o.command.action == action for o in self.voice)

    @property
    def gestures(self) -> List[Gesture]:
        return [g for _, g in self.hand_gestures]


def shoulder_width(pose_lm, settings: Settings = DEFAULT_SETTINGS, aspect=1.0):
    """Shoulder-to-shoulder distance, or None if the shoulders aren't visible."""
    l, r = pose_lm[LEFT_SHOULDER], pose_lm[RIGHT_SHOULDER]
    if min(l.visibility, r.visibility) < settings.min_visibility:
        return None
    return dist(l, r, aspect)


def hands_of_person(hands: Sequence, pose_lm, shoulder_w,
                    settings: Settings = DEFAULT_SETTINGS, aspect=1.0, labels=None
                    ) -> List[Tuple[int, Gesture]]:
    """The hands that belong to the tracked person, with their gestures.

    ``hands`` is a list of 21-landmark hands. With a person (``pose_lm``), a
    hand counts only if its wrist is within ``hand_near_body`` body-scale units
    of one of the person's pose wrists. The body scale is the shoulder width,
    or - if the shoulders aren't visible - an estimate from the hand's own size.
    With no person (``pose_lm is None``) every visible hand counts.

    ``labels`` - (index, gesture) pairs from a HandTracker (smoothed, duplicates
    removed). Without them each hand is classified on its own.
    Returns ``(hand_index, gesture)`` pairs for the hands that count.
    """
    if labels is None:
        labels = [(i, classify_hand(lm, aspect)) for i, lm in enumerate(hands)]
    out = []
    for i, gesture in labels:
        lm = hands[i]
        if pose_lm is not None:
            scale = shoulder_w or settings.shoulders_per_hand * hand_size(lm, aspect)
            wrists = [pose_lm[LEFT_WRIST], pose_lm[RIGHT_WRIST]]
            if min(dist(lm[0], w, aspect) for w in wrists) > settings.hand_near_body * scale:
                continue
        out.append((i, gesture))
    return out


def gesturer_target(hands: Sequence, hand_gestures, aspect=1.0,
                    pair: Tuple[Gesture, Gesture] = (Gesture.PALM, Gesture.SCISSORS)
                    ) -> Optional[ResumeTarget]:
    """Locate the person who is showing the resume gesture ``pair``.

    Picks the closest pair of hands showing the two gestures among
    ``hand_gestures`` ((index, Gesture) into ``hands``) and returns the region
    where that person should be: a full-height band around the two hands.
    """
    g1, g2 = pair
    first = [hands[i] for i, g in hand_gestures if g is g1]
    second = [hands[i] for i, g in hand_gestures if g is g2]
    if not first or not second:
        return None
    a, b = min(((x, y) for x in first for y in second),
               key=lambda ab: dist(ab[0][0], ab[1][0], aspect))
    hs = (hand_size(a, aspect) + hand_size(b, aspect)) / 2 or 0.05
    xs = (a[0].x, b[0].x)
    side = GESTURER_SIDE_MARGIN * hs / aspect          # height units -> normalised x
    region = Region(max(0.0, min(xs) - side), 0.0, min(1.0, max(xs) + side), 1.0)
    return ResumeTarget(hands=((a[0].x, a[0].y), (b[0].x, b[0].y)), region=region)


def pose_matches_target(pose_lm, target: ResumeTarget) -> bool:
    """Is this pose the person who made the gesture? (shoulder midpoint in their region)"""
    l, r = pose_lm[LEFT_SHOULDER], pose_lm[RIGHT_SHOULDER]
    return target.region.contains((l.x + r.x) / 2, (l.y + r.y) / 2)


class PoseFollower:
    """Tracks whether we are following, whether the pose diagram is drawn, and
    reacts to three two-handed gestures (one hand shows each gesture):

    - ``settings.stop_gesture`` (default open palm + fist): while following, stop.
    - ``settings.resume_gesture`` (default open palm + scissors): while stopped,
      resume - locking onto the person who made the gesture, not whoever is most
      prominent.
    - ``settings.draw_toggle_gesture`` (default fist + scissors): while following,
      show or hide the pose diagram on the body. Tracking itself keeps running.

    The same actions can be spoken (``follower.logic.voice``): "stop following",
    "start following", "show skeleton", "hide skeleton". Voice commands are
    applied before the gestures of the same frame (they were heard before it was
    processed). They say which state is wanted, so one that asks for the current
    state changes nothing. "start following" has no gesturer to lock onto, so
    it follows whoever is most prominent. The skeleton commands are only
    listened for while following a person who is in view - when there is a pose
    diagram to show or hide; otherwise they are dropped, like the show/hide
    gesture isn't listened for while stopped. A voice command that does
    what a half-held gesture was about to do finishes that hold (the hands must
    be lowered before it counts again), so the gesture can't undo it.

    Per frame the caller runs pose + hand detection and calls
    ``update(pose_lm, hands, now, aspect, voice)``. When the result says ``toggled``
    (stopped or resumed), the caller should reset the pose tracker so the old
    person is dropped, and on a resume lock onto ``result.resume_target``.

    While stopped, pose landmarks are ignored: any visible hand may resume, and
    the stop / toggle-drawing gestures are not listened for (only resume is).

    ``settings.mute_gesture`` (default: a thumbs up, one hand) mutes / unmutes the
    microphone, whether following or stopped (while following, only the followed
    person's hands count). While muted, voice commands are dropped unheard - the
    caller also stops capturing the audio (``FrameResult.mic_muted``).
    """

    def __init__(self, settings: Settings = DEFAULT_SETTINGS):
        self.settings = settings
        self.following = True
        self.show_skeleton = True
        self.hand_tracker = HandTracker(settings)
        self.stop_toggle = GestureToggle(gesture_pair(settings, "stop_gesture"), settings)
        self.resume_toggle = GestureToggle(gesture_pair(settings, "resume_gesture"), settings)
        self.draw_toggle = GestureToggle(gesture_pair(settings, "draw_toggle_gesture"), settings)
        self.mic_muted = False
        mute = gesture_pair(settings, "mute_gesture")
        self.mute_toggle = GestureToggle(mute, settings) if mute else None
        self._flash_until = 0.0
        self._flash_text = ""

    def update(self, pose_lm, hands: Sequence, now: float, aspect: float = 1.0,
               voice: Sequence = ()) -> FrameResult:
        """Advance one frame.

        pose_lm: the 33 pose landmarks of the detected person, or None.
        hands:   list of 21-landmark hands visible in the frame.
        now:     timestamp in seconds (session time for live, video time for files).
        aspect:  frame width / height (landmarks are normalised per axis).
        voice:   voice commands heard since the previous frame, in order
                 (``VoiceCommand`` values, or records with a ``.command``).
        """
        outcomes = []
        for v in voice if not self.mic_muted else ():     # muted: nothing is listened to
            command = getattr(v, "command", v)
            if command in SKELETON_COMMANDS and not (self.following and pose_lm is not None):
                continue          # no pose diagram to show / hide: not listened for
            outcomes.append(self._apply_voice(command, now))
        applied = {o.command.action for o in outcomes if o.applied}
        v_stop, v_resume, v_draw = ("stop" in applied, "resume" in applied,
                                    "toggle_drawing" in applied)

        owner_pose = pose_lm if self.following else None  # while stopped, any hand may resume
        sw = shoulder_width(owner_pose, self.settings, aspect) if owner_pose else None
        tracked = self.hand_tracker.update(hands, now, aspect)   # smoothed, de-duplicated
        hand_gestures = hands_of_person(hands, owner_pose, sw, self.settings, aspect,
                                        [(i, shown) for i, shown, _ in tracked])
        owned = {i for i, _ in hand_gestures}
        confirmed = [(i, c) for i, _, c in tracked if i in owned]
        confirmed_gestures = [g for _, g in confirmed]

        target = None
        if self.following:
            toggled_stop = self.stop_toggle.update(confirmed_gestures, now)
            toggled_draw = self.draw_toggle.update(confirmed_gestures, now)
            self.resume_toggle.reset()           # not listened for while following
            toggled_resume = False
        else:
            toggled_resume = self.resume_toggle.update(confirmed_gestures, now)
            self.stop_toggle.reset()
            self.draw_toggle.reset()             # nothing to draw while stopped
            toggled_stop = toggled_draw = False

        # the thumbs up (one hand) mutes / unmutes the microphone, stopped or not
        toggled_mute = self.mute_toggle is not None and \
            self.mute_toggle.update(confirmed_gestures, now)
        if toggled_mute:
            self.mic_muted = not self.mic_muted

        if toggled_stop:
            self.following = False
        if toggled_resume:
            self.following = True
            target = gesturer_target(hands, confirmed, aspect, self.resume_toggle.pair)
        if toggled_draw:
            self.show_skeleton = not self.show_skeleton

        for fired, text in ((toggled_stop, "FOLLOWING STOPPED"),
                            (toggled_resume, "FOLLOWING RESUMED"),
                            (toggled_draw, "POSE DRAWING " +
                             ("ON" if self.show_skeleton else "OFF")),
                            (toggled_mute, "MICROPHONE " +
                             ("MUTED" if self.mic_muted else "ON"))):
            if fired:
                self._flash(text, now)

        # changes made by voice count as toggles too (the caller resets / re-locks
        # the pose tracker the same way; a voice resume has no gesturer to lock onto)
        toggled_stop, toggled_resume = toggled_stop or v_stop, toggled_resume or v_resume
        toggled_draw = toggled_draw or v_draw

        status = Status.STOPPED if not self.following else \
            (Status.FOLLOWING if owner_pose else Status.SEARCHING)
        options = [GestureOption("stop", self.stop_toggle.pair, self.stop_toggle.phase,
                                 self.stop_toggle.hold_elapsed(now)),
                  GestureOption("toggle_drawing", self.draw_toggle.pair, self.draw_toggle.phase,
                                self.draw_toggle.hold_elapsed(now))] if self.following else \
            [GestureOption("resume", self.resume_toggle.pair, self.resume_toggle.phase,
                          self.resume_toggle.hold_elapsed(now))]
        if self.mute_toggle is not None:
            options.append(GestureOption("mute", self.mute_toggle.pair, self.mute_toggle.phase,
                                         self.mute_toggle.hold_elapsed(now)))
        return FrameResult(
            following=self.following,
            status=status,
            show_skeleton=self.show_skeleton,
            toggled=toggled_stop or toggled_resume,
            toggled_stop=toggled_stop, toggled_resume=toggled_resume, toggled_draw=toggled_draw,
            mic_muted=self.mic_muted, toggled_mute=toggled_mute,
            hand_gestures=hand_gestures,
            flash_text=self._flash_text if now < self._flash_until else None,
            options=options,
            resume_target=target,
            voice=outcomes,
        )

    # ---- voice ------------------------------------------------------------------------
    def _flash(self, text, now):
        self._flash_text, self._flash_until = text, now + self.settings.flash_seconds

    def _apply_voice(self, command: VoiceCommand, now: float) -> VoiceOutcome:
        """Carry out one voice command (before this frame's gestures are looked at)."""
        if not isinstance(command, VoiceCommand):
            raise TypeError(f"expected a VoiceCommand, got {command!r}")
        said = f'"{command.phrase}"'
        if command is VoiceCommand.STOP_FOLLOWING:
            if not self.following:
                return self._ignored(command, "already stopped", now)
            self.following = False
            self._flash(f"FOLLOWING STOPPED (said {said})", now)
        elif command is VoiceCommand.START_FOLLOWING:
            if self.following:
                return self._ignored(command, "already following", now)
            self.following = True
            self._flash(f"FOLLOWING RESUMED (said {said})", now)
        else:
            show = command is VoiceCommand.SHOW_SKELETON
            if self.show_skeleton == show:
                return self._ignored(command, "already " + ("shown" if show else "hidden"), now)
            self.show_skeleton = show
            self.draw_toggle.consume()   # a half-held show/hide gesture would undo this
            self._flash(f"POSE DRAWING {'ON' if show else 'OFF'} (said {said})", now)
        return VoiceOutcome(command, applied=True)

    def _ignored(self, command, detail, now) -> VoiceOutcome:
        self._flash(f'Heard "{command.phrase}" - {detail}', now)
        return VoiceOutcome(command, applied=False, detail=detail)
