"""Pure-Python detection & decision logic. Must NOT import cv2, mediapipe or the
audio libraries (enforced by tests/test_layering.py)."""
from .actions import Action, ActionKind, ActionLog, format_report
from .announcements import announcements
from .audio_file import AudioFile, AudioFileWriter, AudioRecord, audio_path_for, \
    command_record, is_audio_file, level_record, rejected_record
from .config import DEFAULT_SETTINGS, Settings
from .gestures import Gesture, GesturePhase, GestureToggle, HandTracker, classify_hand, \
    gesture_pair, pair_name
from .landmark_file import FrameRecord, Landmark, LandmarkFile, LandmarkFileWriter, \
    is_landmark_file
from .paths import OUTPUTS_DIR, PROJECT_ROOT, SCENARIO_DIR
from .scenarios import DEFAULT_SCENARIO_DIR, VIDEO_EXTENSIONS, find_scenarios, \
    is_video_file, scenario_stem
from .tracking import FrameResult, GestureOption, PoseFollower, Region, ResumeTarget, Status, \
    gesturer_target, hands_of_person, pose_matches_target, shoulder_width
from .voice import COMMAND_PHRASES, SKELETON_COMMANDS, RecordedVoice, VoiceCommand, \
    VoiceOutcome, quoted, useful_commands

__all__ = [
    "Action", "ActionKind", "ActionLog", "format_report", "announcements",
    "AudioFile", "AudioFileWriter", "AudioRecord", "audio_path_for", "command_record",
    "is_audio_file", "level_record", "rejected_record",
    "DEFAULT_SETTINGS", "Settings",
    "Gesture", "GesturePhase", "GestureToggle", "HandTracker", "classify_hand", "gesture_pair",
    "pair_name",
    "FrameRecord", "Landmark", "LandmarkFile", "LandmarkFileWriter", "is_landmark_file",
    "OUTPUTS_DIR", "PROJECT_ROOT", "SCENARIO_DIR",
    "DEFAULT_SCENARIO_DIR", "VIDEO_EXTENSIONS", "find_scenarios", "is_video_file",
    "scenario_stem",
    "FrameResult", "GestureOption", "PoseFollower", "Region", "ResumeTarget", "Status",
    "gesturer_target", "hands_of_person", "pose_matches_target", "shoulder_width",
    "COMMAND_PHRASES", "SKELETON_COMMANDS", "RecordedVoice", "VoiceCommand", "VoiceOutcome",
    "quoted", "useful_commands",
]
