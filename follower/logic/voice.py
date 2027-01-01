"""Voice commands: the fixed vocabulary, and how heard commands reach the logic.

Pure Python. Speech recognition itself lives in ``follower.audio``; this module
only knows the four command phrases and how they map onto the same actions as
the gestures:

    "start following"  -> resume following   (like open palm + scissors)
    "stop following"   -> stop following     (like open palm + fist)
    "show skeleton"    -> show the pose diagram
    "hide skeleton"    -> hide the pose diagram

Unlike the show/hide *gesture*, which toggles, the two skeleton commands say
which state is wanted, so repeating one is harmless.

Timing rule (what makes voice replayable): a command stamped ``t`` on the
session clock is applied on the first video frame whose timestamp is ``>= t``.
Live capture stamps commands so that this holds exactly, and ``RecordedVoice``
applies recorded ones with the same rule, so a replay makes the same decisions
on the same frames as the live session did.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Optional


class VoiceCommand(Enum):
    START_FOLLOWING = "start following"
    STOP_FOLLOWING = "stop following"
    SHOW_SKELETON = "show skeleton"
    HIDE_SKELETON = "hide skeleton"

    @property
    def phrase(self) -> str:
        """What to say, e.g. 'stop following'."""
        return self.value

    @property
    def key(self) -> str:
        """Identifier used in files, e.g. 'stop_following'."""
        return self.name.lower()

    @property
    def action(self) -> str:
        """The gesture action it corresponds to: 'stop', 'resume' or 'toggle_drawing'."""
        return _ACTION[self]

    @classmethod
    def from_phrase(cls, text: str) -> Optional["VoiceCommand"]:
        """Exact phrase (case / spacing insensitive) -> command, else None."""
        norm = " ".join(str(text).lower().split())
        return next((c for c in cls if c.value == norm), None)

    @classmethod
    def from_key(cls, key: str) -> "VoiceCommand":
        """'stop_following' -> STOP_FOLLOWING. Raises ValueError if unknown."""
        try:
            return cls[str(key).upper()]
        except KeyError:
            raise ValueError(f"unknown voice command {key!r}") from None


_ACTION = {VoiceCommand.START_FOLLOWING: "resume", VoiceCommand.STOP_FOLLOWING: "stop",
           VoiceCommand.SHOW_SKELETON: "toggle_drawing",
           VoiceCommand.HIDE_SKELETON: "toggle_drawing"}

COMMAND_PHRASES = tuple(c.phrase for c in VoiceCommand)
# only listened for while following a person who is in view (there is a pose diagram)
SKELETON_COMMANDS = frozenset({VoiceCommand.SHOW_SKELETON, VoiceCommand.HIDE_SKELETON})


def quoted(command: VoiceCommand) -> str:
    """'"stop following"' - how a command is shown to the user."""
    return f'"{command.phrase}"'


def useful_commands(following: bool, show_skeleton: bool,
                    person_in_view: bool = True) -> List[VoiceCommand]:
    """The commands that would change something right now (for on-screen hints).

    The skeleton commands are only listened for while following a person who is
    in view; while stopped only "start following" is.
    """
    if not following:
        return [VoiceCommand.START_FOLLOWING]
    if not person_in_view:
        return [VoiceCommand.STOP_FOLLOWING]
    return [VoiceCommand.STOP_FOLLOWING,
            VoiceCommand.HIDE_SKELETON if show_skeleton else VoiceCommand.SHOW_SKELETON]


@dataclass(frozen=True)
class VoiceOutcome:
    """What a heard command did (reported in ``FrameResult.voice``)."""
    command: VoiceCommand
    applied: bool          # False: it asked for the state things were already in
    detail: str = ""       # why nothing changed, e.g. 'already following'


class RecordedVoice:
    """Replays recorded commands with the live timing rule: ``poll(t)`` returns
    every command stamped ``<= t`` that hasn't been returned yet, in order.

    ``records`` are anything with ``.t`` (and usually ``.command``) - e.g. the
    records of an ``AudioFile``; poll returns them unchanged. They must be in
    time order (as recorded).
    """

    def __init__(self, records: Iterable):
        self._records = list(records)
        self._next = 0

    def poll(self, t: float) -> list:
        start = self._next
        while self._next < len(self._records) and self._records[self._next].t <= t:
            self._next += 1
        return self._records[start:self._next]

    def remaining(self) -> list:
        """Records after the last poll (e.g. said after the last video frame)."""
        out, self._next = self._records[self._next:], len(self._records)
        return out
