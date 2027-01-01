"""Pose follower with gesture toggle - entry point.

- Locks onto the first person MediaPipe detects and draws their pose "sticks".
- Holding an OPEN PALM in one hand and a FIST in the other for 3 seconds stops
  following. Holding an OPEN PALM and SCISSORS (index + middle finger out,
  thumb tucked) for 3 seconds resumes it - locking onto whoever made the
  gesture. Holding a FIST and SCISSORS for 3 seconds shows/hides the pose
  diagram on the body, without affecting tracking. A THUMBS UP (one hand,
  other fingers curled) held for 3 seconds mutes / unmutes the microphone.
  Each gesture must be lowered before it counts again.
- Voice commands do the same, spoken into the microphone alongside the live
  camera: "stop following", "start following" (follows whoever is in view),
  "show skeleton", "hide skeleton" (the last two only while a person is
  followed). Recognition is offline and restricted to these phrases; only
  privacy-safe metadata about the audio is ever kept. With no microphone (or
  audio library) the app simply runs on gestures alone.
- Each change is also said out loud, in an American English female voice
  ("Tracking stopped", "Tracking started", "Skeleton shown", "Skeleton hidden",
  "Microphone muted", "Microphone unmuted"); --no-announce turns that off.
- A header at the top of the image always shows which of these are currently
  available and what each one will do.

Uses the live camera when one is available; otherwise runs on the recordings
in tests/scenarios/. ``--record`` saves a live session (video + MediaPipe
landmarks + voice metadata + actions log) into outputs/. See
``python follow_pose.py --help``.

Keys: q / ESC = quit.

Code layout:
  follower/logic/   gesture + voice + follow/stop logic (pure Python, no cv2/mediapipe)
  follower/audio/   microphone capture + offline command recognition
  follower/vision/  camera/video capture, MediaPipe inference, drawing, main loop
  tests/            test-only code and recorded scenarios
"""
import sys

from follower.vision.app import main

if __name__ == "__main__":
    sys.exit(main())
