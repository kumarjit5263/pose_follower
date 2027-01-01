"""Main loop: pick an input, run detection + logic, draw, display, save outputs.

Inputs:
  1. the live camera, if one is available (``--record`` also saves the session);
  2. otherwise every recording under tests/scenarios/ (or ``--scenarios DIR``):
     videos, and ``.landmarks.jsonl`` MediaPipe recordings (replayed without video);
  3. ``--video PATH ...`` skips the camera and plays the given files/folders.

Voice commands ("start following", "stop following", "show skeleton", "hide
skeleton") are listened for on the microphone alongside the live camera; if no
microphone / audio system is available the app runs on gestures alone. Live
sessions also announce each change out loud ("Tracking stopped", "Skeleton
shown", ...). Landmark recordings with an ``.audio.jsonl`` next to them replay
their voice commands.

For every recording processed, ``outputs/<name>/`` receives the action log -
``<name>.actions.txt`` for videos (plus the extracted ``<name>.landmarks.jsonl``),
``<name>.replay.actions.txt`` for landmark recordings. Live sessions write files
only with ``--record`` (including ``<name>.audio.jsonl``: voice metadata, no audio).
"""
import argparse
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2

from follower.audio.announcer import Announcer
from follower.audio.listener import LEVEL_WINDOW, VoiceListener, VoiceUnavailable, \
    list_microphones
from follower.audio.recognizer import DEFAULT_MIN_SCORE, SAMPLE_RATE
from follower.audio.recording import FORMATS as AUDIO_FORMATS, AudioRecorder
from follower.logic import DEFAULT_SCENARIO_DIR, DEFAULT_SETTINGS, OUTPUTS_DIR, ActionLog, \
    PoseFollower, Settings, VIDEO_EXTENSIONS, announcements, find_scenarios, is_landmark_file, \
    quoted, scenario_stem
from follower.logic.audio_file import COMMAND

from .capture import LandmarkReplay, open_camera, open_replay, open_video
from .detector import Detection, MediaPipeDetector, NoDetector
from .drawing import render
from .outputs import SessionOutputs, describe_source
from .voice_feed import LiveVoice, RecordedVoiceFeed

WINDOW = "Pose Follower"
MUTE_TAIL = 0.2            # s after an announcement the microphone is still ignored (echo)
QUIT_KEYS = (ord("q"), 27)  # q / ESC


@dataclass
class RunSummary:
    name: str
    frames: int = 0
    toggles: List[Tuple[float, bool]] = field(default_factory=list)  # (time, following after)
    quit: bool = False                     # user asked to quit everything
    log: Optional[ActionLog] = None        # the major actions detected
    files: List[Path] = field(default_factory=list)  # output files written
    voice: Optional[object] = None         # the voice feed used, if any

    @property
    def person_frames(self) -> int:
        """Frames where a followed person was in view."""
        return self.log.following_frames if self.log else 0


def display_available() -> bool:
    """False on a headless Linux box (Qt would abort the process on imshow)."""
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def _detections(source, detector):
    """(image, t, Detection) per frame - from MediaPipe, or from a landmark recording."""
    if isinstance(source, LandmarkReplay):
        for canvas, t, rec in source.frames():
            yield canvas, t, Detection.from_record(rec)
    else:
        for img, t in source.frames():
            yield img, t, detector.process(img)


def _print_voice(name, now, result):
    """Console line per voice command heard (a stop / resume is printed separately)."""
    for o in result.voice:
        what = (f" - {o.detail}, nothing changed" if not o.applied else
                "" if o.command.action != "toggle_drawing" else
                f" -> POSE DRAWING {'ON' if result.show_skeleton else 'OFF'}")
        print(f"  [{name} t={now:6.2f}s] heard {quoted(o.command)}{what}")


def run_source(source, display: bool = True, outputs: Optional[SessionOutputs] = None,
               settings: Settings = DEFAULT_SETTINGS, detector_factory=None,
               duration: Optional[float] = None, voice=None, announcer=None) -> RunSummary:
    """Run the follower over one source until it ends, ``duration`` s pass, or the user quits.

    ``voice``: a voice feed (``voice_feed.LiveVoice`` for the microphone). A landmark
    recording with an ``.audio.jsonl`` next to it replays that automatically.
    ``announcer``: says each change out loud (live sessions).
    ``detector_factory`` exists so tests can substitute scripted detections.
    """
    summary = RunSummary(source.name)
    follower = PoseFollower(settings)
    log = ActionLog(settings)
    replay = isinstance(source, LandmarkReplay)
    if voice is None and getattr(source, "audio", None) is not None:
        voice = RecordedVoiceFeed(source.audio)
    summary.voice = voice
    started = time.monotonic()
    detector_factory = detector_factory or MediaPipeDetector
    with (NoDetector() if replay else detector_factory()) as detector:
        try:
            for index, (frame, now, det) in enumerate(_detections(source, detector)):
                if duration is not None and now > duration:
                    break
                h, w = frame.shape[:2]
                audio = voice.poll(now) if voice is not None else []
                if isinstance(voice, LiveVoice) and (change := voice.status_change()):
                    print(f"  Voice commands: {change}")
                result = follower.update(det.pose_lm, det.hands, now, aspect=w / h,
                                         voice=[r for r in audio if r.type == COMMAND])
                log.observe(result, now)
                _print_voice(source.name, now, result)
                if isinstance(voice, LiveVoice):
                    voice.set_muted(result.mic_muted)     # thumbs up: stop / resume hearing
                if result.toggled_mute:
                    print(f"  [{source.name} t={now:6.2f}s] MICROPHONE "
                          f"{'MUTED' if result.mic_muted else 'UNMUTED'}")
                if announcer is not None:
                    for text in announcements(result):
                        announcer.say(text)
                    if change := announcer.status_change():
                        print(f"  Announcements: {change}")
                if result.toggled:
                    # stop: let go of the old person; resume: lock onto the person
                    # who made the gesture (or whoever is in view if unknown)
                    detector.reset_pose()
                    detector.lock_on(result.resume_target if result.following else None)
                    summary.toggles.append((now, result.following))
                    print(f"  [{source.name} t={now:6.2f}s] "
                          f"{'FOLLOWING RESUMED' if result.following else 'FOLLOWING STOPPED'}")
                summary.frames += 1

                if outputs is not None:
                    outputs.write_input(index, now, frame, det)   # before drawing on it
                    outputs.write_audio(audio)
                render(frame, det, result, settings, show_hands=replay, voice=voice, t=now)
                if outputs is not None:
                    outputs.write_annotated(frame, now)
                if display:
                    cv2.imshow(WINDOW, frame)
                    delay = 1
                    if not source.live:  # play files no faster than real time
                        delay = max(1, int((started + now - time.monotonic()) * 1000))
                    if cv2.waitKey(delay) & 0xFF in QUIT_KEYS:
                        summary.quit = True
                        break
        except KeyboardInterrupt:
            summary.quit = True
        finally:
            log.finish()
            summary.log = log
            if outputs is not None:
                if voice is not None:
                    outputs.write_audio(voice.rest())   # heard after the last frame
                summary.files = outputs.close(log, describe_source(source, voice))
    return summary


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Follow the first person in view and draw their pose. Holding open palm + "
                    "fist for 3 s stops following; open palm + scissors resumes it (on whoever "
                    "shows it); fist + scissors shows/hides the pose drawing; a thumbs up mutes / "
                    "unmutes the microphone. With a microphone, "
                    "saying \"stop following\", \"start following\", \"show skeleton\" or "
                    "\"hide skeleton\" does the same. Uses the live camera if available, "
                    "otherwise the recordings in tests/scenarios/.")
    p.add_argument("--camera", type=int, default=0, metavar="INDEX",
                   help="camera index to try first (default: 0)")
    p.add_argument("--video", nargs="+", type=Path, metavar="PATH",
                   help="skip the camera and play these videos / .landmarks.jsonl files / folders")
    p.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIO_DIR, metavar="DIR",
                   help="where to look for recordings when no camera is available "
                        f"(default: {DEFAULT_SCENARIO_DIR})")
    p.add_argument("--record", nargs="?", const="", metavar="NAME",
                   help="record a live camera session into OUTPUTS/NAME/: raw video, MediaPipe "
                        "landmarks (.landmarks.jsonl), voice metadata (.audio.jsonl - no audio) "
                        "and the actions log (default NAME: rec_<date>_<time>)")
    p.add_argument("--duration", type=float, metavar="SECONDS",
                   help="stop after this many seconds (of footage)")
    p.add_argument("--outputs", type=Path, default=OUTPUTS_DIR, metavar="DIR",
                   help=f"where output files go (default: {OUTPUTS_DIR})")
    p.add_argument("--annotate", action="store_true",
                   help="also save <name>_annotated.mp4 (the pose diagram as displayed)")
    p.add_argument("--no-save", action="store_true",
                   help="don't write output files when playing recordings")
    p.add_argument("--no-display", action="store_true",
                   help="don't open a window (automatic when no display is available)")
    v = p.add_argument_group("voice commands and announcements (live camera only)")
    v.add_argument("--no-voice", action="store_true",
                   help="don't listen on the microphone for voice commands")
    v.add_argument("--no-announce", action="store_true",
                   help="don't say changes out loud (\"Tracking stopped\", "
                        "\"Skeleton shown\", ...)")
    v.add_argument("--mic", metavar="DEVICE",
                   help="microphone to use: its index or part of its name (default: the "
                        "system default; see --list-mics)")
    v.add_argument("--list-mics", action="store_true",
                   help="list the available microphones and exit")
    v.add_argument("--save-audio", nargs="?", const="mp3", choices=AUDIO_FORMATS,
                   metavar="FORMAT",
                   help="with --record: also save the microphone audio (what the recognizer "
                        "heard, lined up with the video) as NAME.mp3 - or flac / wav - for "
                        "debugging. Contains people's voices; off by default")
    v.add_argument("--voice-threshold", type=float, default=DEFAULT_MIN_SCORE, metavar="SCORE",
                   help="how sure the recognizer must be to accept a command, as a log score "
                        f"(default: {DEFAULT_MIN_SCORE:g}; towards -2.5 = fewer false alarms, "
                        "towards -4 = accepts more)")
    args = p.parse_args(argv)
    if args.save_audio and args.record is None:
        p.error("--save-audio only works together with --record")
    if args.save_audio and args.no_voice:
        p.error("--save-audio needs the microphone - don't combine it with --no-voice")
    return args


def start_voice(args, source, listener_factory=None):
    """Start listening for voice commands next to a live ``source``.

    Returns a LiveVoice feed, or None if voice is disabled. Never raises: if no
    microphone / audio library is available, the feed just reports "off" and
    the session runs on gestures alone. (The listener starts on a background
    thread; status changes are printed from the main loop.)
    """
    if args.no_voice:
        return None
    try:
        factory = listener_factory or VoiceListener
        listener = factory(device=args.mic, min_score=args.voice_threshold).start()
    except Exception as e:     # belt and braces - the listener itself shouldn't raise
        print(f"  Voice commands off: {e}", file=sys.stderr)
        return None
    return LiveVoice(listener, source)


def stop_voice(voice):
    if voice is not None:
        voice.listener.close()


def start_announcer(args, voice, announcer_factory=None):
    """Start the spoken announcements for a live session (None with --no-announce).
    While one plays, the microphone is ignored, so the app never hears itself.
    Never raises: without a speech engine or speaker it just reports "off"."""
    if args.no_announce:
        return None

    def mute(start, end):
        if voice is not None:
            voice.listener.mute(start - 0.05, end + MUTE_TAIL)

    try:
        return (announcer_factory or Announcer)(on_play=mute).start()
    except Exception as e:     # belt and braces - the announcer itself shouldn't raise
        print(f"  Announcements off: {e}", file=sys.stderr)
        return None


def stop_announcer(announcer):
    if announcer is not None:
        announcer.close()


def voice_file_header(voice) -> Optional[dict]:
    """Header values for <name>.audio.jsonl (no device name: it can name a person)."""
    if voice is None:
        return None
    return {"window": LEVEL_WINDOW, "sample_rate": SAMPLE_RATE,
            "recognizer": voice.listener.recognizer_name, "min_score": voice.listener.min_score}


def _list_mics() -> int:
    try:
        mics = list_microphones()
    except VoiceUnavailable as e:
        print(f"Cannot list microphones: {e}", file=sys.stderr)
        return 1
    if not mics:
        print("No microphones found.")
        return 1
    for m in mics:
        print(f"{m['index']:>3}  {m['name']}{'  (default)' if m['default'] else ''}")
    return 0


def _report(s: RunSummary):
    sm = s.log.summary()
    print(f"  {s.frames} frames, person followed in {100 * sm['followed_fraction']:.0f}%, "
          f"{sm['stops']} stop(s), {sm['resumes']} resume(s)"
          + (f", {sm['voice_commands']} voice command(s)" if sm["voice_commands"] else ""))
    for f in s.files:
        print(f"  wrote {f}")


def _record(args, display) -> int:
    camera = open_camera(args.camera)
    if camera is None:
        print(f"--record needs a live camera, but none is available at index {args.camera}.",
              file=sys.stderr)
        return 1
    name = Path(args.record).name if args.record else time.strftime("rec_%Y%m%d_%H%M%S")
    folder = args.outputs / name
    if folder.exists() and any(folder.iterdir()):
        camera.release()
        print(f"{folder} already exists - choose another name.", file=sys.stderr)
        return 1
    how = "press q or ESC in the window" if display else "press Ctrl-C"
    print(f"Recording {camera.name} into {folder}/ - {how} to stop"
          + (f" (or wait {args.duration:g} s)." if args.duration else "."))
    voice = start_voice(args, camera)
    recorder = None
    if args.save_audio and voice is not None:
        recorder = AudioRecorder(folder, name, args.save_audio, session_start=lambda: camera.t0)
        voice.listener.tap = recorder.write_block
        note = f" ({args.save_audio.upper()} unavailable, saving WAV)" if recorder.fell_back \
            else ""
        print(f"Saving the microphone audio to {recorder.path.name}{note} - it contains the "
              "voices of everyone in the room; share it with care.")
    outputs = SessionOutputs(folder, name, camera, raw_video=True, landmarks=True,
                             annotated=args.annotate, audio=voice_file_header(voice))
    announcer = start_announcer(args, voice)
    s = None
    try:
        with camera:
            s = run_source(camera, display=display, outputs=outputs, duration=args.duration,
                           voice=voice, announcer=announcer)
    finally:
        stop_announcer(announcer)
        stop_voice(voice)                     # the listener stops writing before the file closes
        if recorder is not None:
            saved = recorder.close()
            if saved is not None and s is not None:
                s.files.append(saved)
            elif saved is None:
                print("  No microphone audio was recorded (voice input was off).")
            if voice.listener.tap_error:
                print(f"  Saving the audio stopped early: {voice.listener.tap_error}")
    if display:
        cv2.destroyAllWindows()
    _report(s)
    print(f"To use it as a test scenario copy {name}.landmarks.jsonl (no images, replays "
          f"exactly) and/or {name}.mp4 into {DEFAULT_SCENARIO_DIR}/")
    return 0


def _open_file(path: Path):
    return open_replay(path) if is_landmark_file(path) else open_video(path)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.list_mics:
        return _list_mics()
    display = not args.no_display and display_available()
    if not display and not args.no_display:
        print("No display detected - running headless (events are printed below).")
    if args.record is not None:
        return _record(args, display)

    camera = open_camera(args.camera) if args.video is None else None
    if args.video is None and camera is None:
        print(f"No camera available at index {args.camera}; "
              f"looking for recorded scenarios in {args.scenarios}")
    if camera is not None:
        print(f"Using live {camera.name}. Press q or ESC to quit "
              f"(use --record to save the session).")
        voice = start_voice(args, camera)
        announcer = start_announcer(args, voice)
        try:
            with camera:
                s = run_source(camera, display=display, duration=args.duration, voice=voice,
                               announcer=announcer)
        finally:
            stop_announcer(announcer)
            stop_voice(voice)
        if display:
            cv2.destroyAllWindows()
        _report(s)
        return 0

    files = find_scenarios(args.video if args.video is not None else args.scenarios)
    if not files:
        where = ", ".join(map(str, args.video)) if args.video else args.scenarios
        print(f"No camera and no recordings found in {where}.\n"
              f"Put videos ({' '.join(sorted(VIDEO_EXTENSIONS))}) or .landmarks.jsonl files "
              f"there, or pass --video PATH.", file=sys.stderr)
        return 1
    print(f"Playing {len(files)} recording(s)" + (". Press q or ESC to quit." if display else ":"))

    failures = 0
    try:
        for path in files:
            try:
                source = _open_file(path)
            except IOError as e:
                print(f"  {e}", file=sys.stderr)
                failures += 1
                continue
            with source:
                print(f"- {path.name}")
                outputs = None
                if not args.no_save:
                    stem = scenario_stem(path)
                    replay = isinstance(source, LandmarkReplay)
                    outputs = SessionOutputs(args.outputs / stem,
                                             f"{stem}.replay" if replay else stem, source,
                                             landmarks=not replay, annotated=args.annotate)
                s = run_source(source, display=display, outputs=outputs, duration=args.duration)
            _report(s)
            if s.quit:
                break
    finally:
        if display:
            cv2.destroyAllWindows()
    return 1 if failures else 0

