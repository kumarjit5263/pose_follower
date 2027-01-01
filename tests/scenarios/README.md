# Recorded test scenarios

Recordings in this folder are used in two ways:

1. **As the app's input when no camera is available.** `python follow_pose.py`
   tries the camera first; if there is none it plays everything here and writes
   `outputs/<name>/<name>.replay.actions.txt` (the action log) for each.
2. **As regression tests.** `python -m pytest -m scenario` replays each one
   through the full app and checks it (see [Checks](#checks)).

## Included recordings

Live webcam sessions (1280x720, ~8-10 fps) recorded with `--record`. Landmarks
and voice metadata only - no images or sound.

| Recording | Length | What happens | Result |
|---|---|---|---|
| `gesture_check` | ~50 s | Every gesture, camera + microphone: hide the pose diagram (~6.0 s), show it again (~12.1 s), stop (~18.2 s), resume (~29.4 s), a too-short fist + scissors (1.8 s), then a thumbs up mutes the microphone (~41.6 s) and another unmutes it (~47.3 s). | stop, resume; 2 drawing toggles; mute, unmute |
| `voice_check` | ~59 s | Every voice command, camera + microphone: "stop following" (~5.8 s) and again while stopped - nothing changes (~9.6 s); "start following" (~13.5 s); "hide skeleton" (~18.3 s); "show skeleton" (~22.3 s); a thumbs up mutes (~33.0 s) and another unmutes (~45.9 s) - nothing was heard or recorded in between; "hide skeleton" (~55.0 s). Three other utterances were rejected: one not like any command, two near-misses just below the threshold (-3.55, -3.73). | stop, resume by voice; 3 drawing toggles by voice; mute, unmute |
| `default_check` | ~42 s | Each two-handed gesture once, in the normal flow: hide the pose diagram (~9.9 s), show it again (~16.7 s), stop (~22.8 s), resume (~38.1 s). | stop, resume; 2 drawing toggles |
| `toggle_check` | ~80 s | Repeated attempts: too-short holds of each gesture, then hide the pose diagram (~20.7 s), stop (~46.5 s), a too-short resume, and resume (~74.4 s); the diagram stays hidden after resuming; the person then walks out of view. | stop, resume; 1 drawing toggle |
| `detection_check` | ~56 s | Hand shapes that must **not** change anything: two fists, two scissors, two open palms, a palm with another shape, other shapes, a fist + scissors held only ~1.4 s, and four thumbs-ups held 1.8-2.5 s (~14, 25, 37, 50 s) - each starts the mute hold, none lasts the 3 s it needs. | nothing changes; followed throughout |

Files per recording:

| File | What |
|---|---|
| `<name>.landmarks.jsonl` | The MediaPipe output for every frame, as recorded live. |
| `<name>.audio.jsonl` | The voice metadata recorded live (`gesture_check`, `voice_check`): loudness, recognised commands, rejected speech - no sound. Replayed automatically with the landmarks, so the voice commands happen on the same frames as live. |
| `<name>.live_actions.txt` | The action log the app wrote **live** while recording. |
| `<name>.expected.json` | The expected result (see below). |

`default_check` and `toggle_check` were recorded before voice commands and the
thumbs up existed; they contain neither, so their live logs still hold. So did
`detection_check`'s - until the thumbs up gave its four thumbs-ups a meaning;
its live log was removed, and `detection_check.expected.json` states the
result under the current rules.

## Checks

For every recording here, `tests/test_scenario_files.py`:

- **replays it and compares with `<name>.expected.json`** (if present):

  ```json
  {
    "description": "What the recording shows.",
    "toggles": [false, true],
    "actions": ["START", "PERSON_FOUND", "GESTURE_STARTED", "FOLLOWING_STOPPED",
                "GESTURE_STARTED", "FOLLOWING_RESUMED", "PERSON_FOUND", "END"],
    "min_followed_fraction": 0.5
  }
  ```

  - `toggles` - following state after each stop / resume (`false` = stopped,
    `true` = resumed), in order.
  - `actions` - the exact sequence of actions in the log (see the main README
    for their meanings).
  - `min_followed_fraction` - minimum fraction of frames in which the person
    was followed and in view.
  - optional `stop_gesture` / `resume_gesture` / `draw_toggle_gesture` /
    `mute_gesture` (e.g. `["PALM", "FIST"]`, `["THUMBS_UP"]`, or `null` for
    "not listened for") - check under different gesture rules than the app's
    defaults. Both checks below replay under them.

- **checks the replay reproduces `<name>.live_actions.txt` exactly** (if
  present) - every action, in order, to the millisecond. A replay feeds the
  recorded MediaPipe output through the same logic with the same timestamps,
  so any difference means the logic (or its settings) has changed since the
  recording was made. If that change is intended, re-record the scenario -
  or, if the recording is still worth keeping as input, delete its live log
  and state the new result in `<name>.expected.json` (as for `detection_check`).

Also, for the recordings where the microphone was muted with the thumbs up,
that their voice metadata holds nothing from the muted time; and that
`detection_check`'s thumbs-ups are recognised as such.

Videos (`.mp4 .mov .avi .mkv .webm .m4v`) can be added too; MediaPipe is then
run on them, so their results can vary slightly between MediaPipe versions and
they are only compared with `<name>.expected.json`.

## Adding a scenario

1. Record it: `python follow_pose.py --record NAME` (stop with `q`).
2. Check `outputs/NAME/NAME.actions.txt` shows what you intended.
3. Copy `outputs/NAME/NAME.landmarks.jsonl` here (with
   `outputs/NAME/NAME.audio.jsonl`, if the microphone was on), and
   `outputs/NAME/NAME.actions.txt` here as `NAME.live_actions.txt`.
4. Write `NAME.expected.json`: a description of what you did, and the
   `toggles` / `actions` from the action log.
5. Run `python -m pytest -m scenario`.

**Privacy:** videos contain people's faces, so `.gitignore` excludes video files
(`*.mp4`, `*.mov`, `*.avi`) and `outputs/` from git. Landmark files, audio
metadata, logs and expectations are tracked - they hold body-joint coordinates,
loudness levels and recognised commands only (no images, sound, transcripts or
device names), but check that everyone recorded agrees.
