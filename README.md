# pose_follower

Follows the first person who comes into view, draws their pose diagram (the
"stick figure") on them, and lets them control it with two-handed gestures:
stop following, resume following (locking onto whoever made the gesture), and
show / hide the pose diagram. The same actions can be spoken - "stop
following", "start following", "show skeleton", "hide skeleton" - into the
microphone while the camera runs, and the app says each change out loud
("Tracking stopped", "Skeleton shown", ...). Speech is recognised offline, and
only privacy-safe metadata about the audio is ever kept (no sound, no
transcript).

It uses the live camera when one is available; otherwise it plays the recorded
sessions in `tests/scenarios/`. Live sessions can be recorded (`--record`) and
replayed later with exactly the same results, which is how the test scenarios
are made.

- [Quick start](#quick-start)
- [Gestures](#gestures)
- [Voice commands](#voice-commands)
- [What you see on screen](#what-you-see-on-screen)
- [Running](#running)
- [Recording and replaying sessions](#recording-and-replaying-sessions)
- [Output files](#output-files)
- [Settings](#settings)
- [How it works](#how-it-works)
- [Code layout](#code-layout)
- [Tests](#tests)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)

## Quick start

Requires Python 3.12 (Linux or macOS; the setup script is bash). For voice
commands on Linux, also install PortAudio: `sudo apt install libportaudio2`
(macOS / Windows need nothing extra). Without it everything else still works.

```bash
./setup_env.sh              # create .venv and install everything (safe to re-run)
source .venv/bin/activate
python follow_pose.py       # live camera (+ microphone) if present, else the recordings in tests/scenarios/
python -m pytest            # run the test suite
```

## Gestures

Each gesture is held for **3 seconds**. Three use **two hands, one showing
each hand shape**; the thumbs up uses one. Which gestures are available
depends on whether you're being followed:

| Hold... | ...to | Available |
|---|---|---|
| open palm + **fist** | **STOP** following | while following |
| open palm + **scissors** | **RESUME** following - and lock onto the person who made the gesture, even if someone else is more prominent | while stopped (from anyone in view) |
| **fist** + **scissors** | **show / hide** the pose diagram on the body; tracking keeps running either way | while following |
| **thumbs up** (one hand) | **mute / unmute** the microphone - while muted nothing is heard (voice commands are ignored) or recorded | always (while following: the followed person's hand) |

The hand shapes:

| Shape | Fingers | Thumb |
|---|---|---|
| open palm | all four straight | out |
| fist | all four curled | tucked in |
| scissors | index + middle straight, ring + pinky curled | tucked in |
| thumbs up | all four curled | straight, well out from the fingers, pointing up (leaning at most 60°) |

Anything else - e.g. a V-sign with the thumb out, a thumb pointing sideways
or down, an open hand with the thumb folded in, three fingers - is read as
*none* and never triggers anything. Two identical shapes (two fists, two
palms, ...) aren't a gesture. A thumbs up with a fist (or anything) on the
other hand is just a thumbs up.

Rules of the hold:

- **3 s hold.** A progress bar shows it. It starts counting when both shapes
  first appear, but is only shown (and logged) once they've been seen together
  for 0.4 s, so momentary mis-detections while your hands change shape never
  start one.
- **Short drop-outs are tolerated.** If the detector loses the hands for up to
  0.3 s the hold continues; longer, and it starts again.
- **Lower your hands afterwards.** After a gesture fires it's ignored until it
  has been gone for 0.5 s, so holding it longer never repeats it. This matters
  for the pose-diagram toggle (following stays on, so the same gesture stays
  available) and the thumbs up. Stop and resume can't repeat anyway: once
  stopped only resume is listened for, and vice versa.
- **Only the followed person's hands count** while following - a bystander's
  gesture is ignored. While stopped, anyone's hands count (so anyone can resume).
- **Resuming doesn't change the pose diagram** - if it was hidden, it stays hidden.
  Neither stopping nor resuming changes the microphone's mute.

## Voice commands

While the live camera runs, the app also listens on the microphone. Say one of
these on its own, with a short pause before and after:

| Say... | ...to | Like the gesture |
|---|---|---|
| **"stop following"** | **STOP** following | open palm + fist |
| **"start following"** | **RESUME** following - whoever is most prominent in view (a voice has no position to lock onto) | open palm + scissors |
| **"show skeleton"** | **show** the pose diagram | fist + scissors (when hidden) |
| **"hide skeleton"** | **hide** the pose diagram | fist + scissors (when shown) |

- **It acts about half a second after you finish speaking** - no 3 s hold.
- **Commands say which state you want.** Unlike the show/hide gesture, which
  toggles, "hide skeleton" always hides. A command that asks for the state
  things are already in (e.g. "start following" while following) changes
  nothing; it is shown on screen and logged as such.
- **"show skeleton" / "hide skeleton" are only listened for while a person is
  being followed** - when there is a pose diagram to show or hide. While
  stopped, or with nobody in view, they are ignored (not acted on, not shown,
  not logged), just as the show/hide gesture isn't listened for while stopped.
- **Voice and gestures work together.** A command is applied before that
  frame's gestures. If you say what a half-held gesture was about to do (e.g.
  "hide skeleton" while holding fist + scissors to hide it), the command does
  it and the hold ends there - lower your hands before using that gesture
  again - so the gesture can't undo it a moment later.
- **Other speech is ignored.** Speech that isn't one of the commands is
  rejected (the microphone indicator briefly shows *not a command*), as is
  speech longer than 5 s - though a sentence containing a command word, such
  as "stop talking", can occasionally pass for a command (see below).
- **Anyone in the room can give a command.** There's no speaker identification
  (by design: it would need a voice print).
- **No microphone? No problem.** If there's no microphone, the audio library is
  missing, or the microphone is unplugged mid-session, the app says why
  (console + `MIC OFF` on screen) and carries on with gestures. `--no-voice`
  turns listening off; `--mic` picks a microphone (`--list-mics` lists them).
- **The app says each change out loud** - see [Announcements](#announcements).
- Voice is only listened for with the **live camera**. Recorded sessions
  replay the voice commands they recorded (see
  [Recording and replaying](#recording-and-replaying-sessions)); video files
  carry no voice.

### Announcements

In live sessions the app says what just happened, whether a gesture or a
voice command did it:

| When | It says |
|---|---|
| following stops | "Tracking stopped" |
| following resumes | "Tracking started" |
| the pose diagram is shown / hidden | "Skeleton shown" / "Skeleton hidden" |
| the microphone is muted / unmuted (thumbs up) | "Microphone muted" / "Microphone unmuted" |

- **Voice: American English, female.** On macOS the built-in `say` with the
  voice *Samantha* (installed with macOS; if it's missing: Allison, Ava, Susan,
  Zoe, Nicky, Joelle or Kathy - the first one installed; failing all of them
  the system voice). Elsewhere espeak-ng (installed with the app) with its US
  English female voice (`en-us+f2`, pitched like an adult woman's, ~210 Hz),
  played on the default speaker. The console says which is used
  (`Announcements: speaking with ...`). Without either, or without a speaker,
  it says so (`Announcements: off - ...`) and everything else works as
  before. `--no-announce` turns them off.
- **The app doesn't listen to itself.** While an announcement plays (and for
  0.2 s after), the microphone is ignored, so the announcement can't be taken
  for a command or run into a command you say right after it - tested with a
  microphone that hears the speaker: a reply 0.4 s after an announcement was
  recognised 6 times in 6 with this, and 1 in 6 without it. (A command said *while*
  an announcement plays is ignored - wait for it to finish.) The phrases were
  also chosen to sound unlike the commands: on synthetic speech none of them
  came close to being accepted as one, whereas "Capture started" did.
- Recordings and replays are silent.

### How it's recognised

First a speech detector finds where each utterance starts and ends. It
listens only to the speech frequencies (150-4000 Hz, so hum, rumble and a
microphone's DC offset don't count), compares the loudness
with the room's noise floor (re-estimated continuously from the last 4 s), and
ignores single clicks - so steady room noise, a fan, or a microphone whose gain
wanders can't make it think someone is talking. Each utterance is then decoded
by [PocketSphinx](https://github.com/cmusphinx/pocketsphinx), which runs on your
computer (no network; its English model is part of the pip package) and is
only allowed to hear the four phrases - it never transcribes anything else,
even in memory. Since that forces any speech onto its closest phrase, each
result gets a confidence score and is rejected below a threshold
(`--voice-threshold`, default `-3.5`). Measured on synthetic speech (espeak-ng:
10 voices x 4 commands; 40 other sentences x 4 voices, 30 of them containing
"stop", "start", "show", "hide", "following" or "skeleton"):

| `--voice-threshold` | Commands recognised (US-English voices) | Other sentences taken as a command |
|---|---|---|
| `-2.5` | 46% (70%) | 3% |
| `-3.0` | 68% (85%) | 4% |
| **`-3.5`** (default) | **84% (100%)** | **6%** |
| `-4.0` | 90% (100%) | 9% |
| `-4.5` | 92% (100%) | 16% - including unrelated ones like "what are you doing" |

At the default, every false alarm sounded nearly like a command ("stopped
following", "showing skeleton", "show me the skeleton key"). Background noise:
all commands were recognised with speech 16 dB above steady noise, 11 of 12 at
12 dB, 4 of 12 at 8 dB; and in rooms modelled on a real session that failed
(noise at -55 dBFS with gain wander, dropouts, clicks, hum or DC offset, speech
at -33 dBFS) every command was recognised. These numbers come from synthetic
speech - treat them as a rough guide. Real voices score closer to the
threshold: in the recorded live session `voice_check` (room ~-45 dBFS, speech
~-28 dBFS) the six accepted commands scored -2.35 to -3.19 (synthetic ones:
about -1.5 to -2.5), and two near-misses at -3.55 and -3.73 were rejected. The threshold
only matters for utterances that were heard: if commands are missed, check
first that speech is detected at all (see
[Troubleshooting](#troubleshooting)), then try `-4`; if they fire by mistake,
raise it towards `-3`.

### Privacy - what is kept of the audio

While muted with the thumbs up, the microphone's audio isn't used at all: not
recognised, not measured, and not saved (a `--save-audio` recording gets
silence for that time, so it stays in step with the video).

Otherwise, audio only ever exists in memory:
it is processed as it arrives and discarded once recognised (a few seconds at
most are held, while an utterance is being decoded) - unless you explicitly
ask for it to be saved for debugging with `--save-audio` (see
[Recording and replaying](#recording-and-replaying-sessions)). The only things recorded
(with `--record`, in `<name>.audio.jsonl`) are: the loudness every 0.25 s in
whole decibels, whether speech was heard in that 0.25 s, each recognised
command (one of the four, with its confidence score), and, for speech that was
not a command, only its duration and which command it came closest to. No
samples, no spectra or other voice features, no transcript, and not the
microphone's name (device names such as "Alice's AirPods" can identify
people) - the file format can't hold any of them (see
[Output files](#output-files)).

## What you see on screen

| Where | What |
|---|---|
| Top (white) | **Header**: each gesture you can do right now and what it will cause, e.g. `Hold open palm + fist to STOP tracking` / `Hold fist + scissors to HIDE the body pose drawing`, or `Hold open palm + scissors to RESUME tracking (on whoever shows it)` while stopped. It updates as things change (e.g. *HIDE* becomes *SHOW*). With a microphone, it also offers `Hold thumbs up to MUTE the microphone` (or *UNMUTE*), and a last line lists what can be said right now, e.g. `Or say "stop following" / "hide skeleton"` (the skeleton commands only while a person is followed; nothing while muted). |
| Below the header | **Status**: `FOLLOWING` (green), `FOLLOWING (searching for person...)` (green, nobody detected right now) or `STOPPED` (red). |
| Below the status | **Banner** (yellow, 1.5 s) after something changes: `FOLLOWING STOPPED`, `FOLLOWING RESUMED`, `POSE DRAWING ON` / `OFF` - with `(said "...")` when done by voice - or `Heard "start following" - already following` for a command that changed nothing. |
| On the person | The **pose diagram** (green joints, cyan bones) - only for the followed person, only while following, and only if not hidden. |
| Under each hand | The recognised shape (`PALM`, `FIST`, `SCISSORS`, `NONE`), for the hands that count. |
| Bottom | **Hold progress** (`HOLD open palm + fist to stop: 1.6 / 3 s` and a bar), or `Lower your hands` after a gesture fired. |
| Dashed yellow box | `locking on...` - right after a resume, where the app is looking for the person who made the gesture. |
| Bottom right | **Microphone**: `MIC` with a level bar (green while speech is heard) and, briefly, `not a command` after other speech; `MIC starting...` while it loads; `MIC OFF` if voice isn't available (the console says why); `MIC MUTED` (red) while muted with the thumbs up. `MIC (recorded)` when replaying recorded voice. |

When replaying a landmark recording (no video), the frame is a blank canvas
and the hand skeletons are drawn too, so the gestures are visible.

## Running

```bash
python follow_pose.py [options]
```

| Option | Meaning |
|---|---|
| *(none)* | Use the live camera if one delivers frames; otherwise play every recording in `tests/scenarios/`. |
| `--camera INDEX` | Camera to try (default `0`). |
| `--video PATH ...` | Skip the camera; play these videos, `.landmarks.jsonl` recordings and/or folders. |
| `--scenarios DIR` | Folder to play when there's no camera (default `tests/scenarios/`). |
| `--record [NAME]` | Record a live camera session (see below). |
| `--duration SECONDS` | Stop after this many seconds of footage. |
| `--outputs DIR` | Where output files go (default `outputs/`). |
| `--annotate` | Also save a video of what the window shows. |
| `--no-save` | Don't write output files when playing recordings. |
| `--no-display` | No window. Automatic when there's no display (e.g. over SSH); events are printed instead. |
| `--no-voice` | Don't listen on the microphone. |
| `--no-announce` | Don't say changes out loud. |
| `--mic DEVICE` | Microphone to use: its index or part of its name (default: the system default). |
| `--list-mics` | List the microphones and exit. |
| `--save-audio [FORMAT]` | With `--record`: also save the microphone audio as `NAME.mp3` (or `flac` / `wav`), for debugging. Contains voices - off by default. |
| `--voice-threshold SCORE` | How sure the recognizer must be to accept a command (default `-3.5`; towards `-2.5` = fewer false alarms, towards `-4` = accepts more). |

Keys: `q` or `Esc` quits. In a window, recordings play at real-time speed;
headless, as fast as possible. Either way their timing (e.g. the 3 s hold) uses
the recording's own timestamps, so results are the same however fast the
computer is.

## Recording and replaying sessions

```bash
python follow_pose.py --record my_session     # press q (or Ctrl-C headless) to stop
```

This runs the app on the camera as normal and saves into `outputs/my_session/`:

| File | Contents |
|---|---|
| `my_session.mp4` | The raw camera footage (mirrored, as processed), re-timed to the real capture rate so a 3 s gesture lasts 3 s on playback. |
| `my_session.landmarks.jsonl` | The MediaPipe output for every frame: pose + hand landmarks. No images. |
| `my_session.audio.jsonl` | What the voice pipeline concluded: loudness, speech yes/no, recognised commands. No audio (see [Voice commands](#voice-commands)). Only if the microphone worked. |
| `my_session.mp3` | Only with `--save-audio`: the microphone audio itself - what the recognizer heard (16 kHz mono) - starting at the video's first frame (to within ~0.1 s), so it lines up with the `.mp4`. **Contains the voices of everyone in the room.** `--save-audio flac` (lossless) or `wav` instead; without the `soundfile` package it is saved as WAV. |
| `my_session.actions.txt` | The timeline of what happened (see [Output files](#output-files)). |
| `my_session_annotated.mp4` | Only with `--annotate`: what the window showed. |

**Debugging voice commands.** Record with `--save-audio`, then

```bash
python -m follower.audio.analyze outputs/my_session/my_session.mp3
```

re-runs the recognition on the saved audio exactly as the live app does and
lists every utterance it heard - when, how long, accepted or why not, the
closest command and its score - plus a timeline of when speech was detected.
Try another threshold with `--threshold -4`; add `--write
outputs/my_session/my_session.audio.jsonl` to replace the session's voice
metadata with the new result, and replaying the `.landmarks.jsonl` then runs
the whole session again with it. Given just an `.audio.jsonl`, the tool
summarises what was heard live (no sound needed). Share the `.mp3` together
with the `.mp4` and `.actions.txt` to report a problem.

An existing folder is never overwritten. To turn a recording into a test
scenario, copy `my_session.landmarks.jsonl` (and `my_session.audio.jsonl`, if
any) into `tests/scenarios/` (and optionally `my_session.actions.txt` as
`my_session.live_actions.txt`, and a `my_session.expected.json`) - see
[tests/scenarios/README.md](tests/scenarios/README.md).

**Replays are exact.** Replaying a `.landmarks.jsonl` file (e.g.
`python follow_pose.py --video outputs/my_session/my_session.landmarks.jsonl`)
feeds the recorded MediaPipe output through the same logic with the same
timestamps, so it makes exactly the same decisions as the live session did -
every action, to the millisecond. No video or MediaPipe is needed. If a
`.audio.jsonl` with the same name sits next to it, its voice commands are
replayed too, each on the same frame as live: the microphone and camera share
one clock, and a command is applied on the first frame captured after it was
recognised - which is exactly the rule the replay uses.

## Output files

Each run on a recording (video or `.landmarks.jsonl`) writes into
`outputs/<name>/` (live sessions only with `--record`):

- `<name>.actions.txt` - the **action log**: a header (source, frame size,
  voice input, the gesture and voice rules), a timeline, and a summary
  (duration, % of frames the person was followed / stopped, number of stops,
  resumes and drawing toggles - by gesture or voice - and voice commands heard
  / acted on).
  Replays of a landmark file are named `<name>.replay.actions.txt`.
- `<name>.landmarks.jsonl` - for video inputs, the MediaPipe output extracted
  from it (replayable like a recording).
- `<name>_annotated.mp4` - with `--annotate`.

Actions in the log:

| Action | Meaning |
|---|---|
| `START` / `END` | Session start / end (with totals). |
| `PERSON_FOUND` / `PERSON_LOST` | The followed person came into / left view (ignoring blips under 0.3 s; stamped when the change began). |
| `GESTURE_STARTED` | A gesture hold began (after 0.4 s), saying what it would do. |
| `GESTURE_TOO_SHORT` | A hold ended before 3 s - nothing changed. |
| `FOLLOWING_STOPPED` / `FOLLOWING_RESUMED` | Following stopped / resumed. |
| `POSE_DIAGRAM_HIDDEN` / `POSE_DIAGRAM_SHOWN` | The pose diagram was hidden / shown. |
| `MICROPHONE_MUTED` / `MICROPHONE_UNMUTED` | The thumbs up muted / unmuted the microphone. |
| `HANDS_LOWERED` | After the pose-diagram toggle, the hands went down, so it can be used again. |
| `VOICE_COMMAND` | A voice command was heard; followed by what it did (e.g. `FOLLOWING_STOPPED`), or says it changed nothing (e.g. already stopped). |

**`.landmarks.jsonl` format** (JSON Lines): the first line is a header -
`{"format": "pose_follower.landmarks", "version": 1, "source", "kind",
"width", "height", "fps", "mirrored", "mediapipe", "created", ...}` (`fps` is
the measured rate; a camera's reported rate is kept as `nominal_fps` if
different). Every further line is one frame: `{"i": index, "t": seconds,
"pose": [[x, y, z, visibility] x 33] or null, "hands": [[[x, y, z] x 21], ...]}`,
in MediaPipe's normalised image coordinates. Values are stored so that they
read back bit-identical to MediaPipe's, which is what makes replays exact.

**`.audio.jsonl` format** (JSON Lines) - the audio counterpart: the first line
is a header - `{"format": "pose_follower.audio", "version": 1, "source",
"kind", "window", "commands", "contains", "recognizer", "min_score",
"sample_rate", "created", "records"}` - and every further line one record, in
time order, on the same clock as the landmark file's frames:

| Record | Meaning |
|---|---|
| `{"type": "level", "t", "db", "speech"}` | Loudness of the last 0.25 s in whole dBFS (`-90` = silence) and whether speech was heard in it. |
| `{"type": "command", "t", "command", "score"}` | A recognised command (`start_following`, `stop_following`, `show_skeleton`, `hide_skeleton`) and its confidence. |
| `{"type": "rejected", "t", "duration", "closest", "score"}` | Speech that wasn't accepted: how long it lasted, the command it was closest to (or `null`) and that score. |

The writer only accepts these typed fields (numbers, yes/no, the fixed command
names) - it cannot store free text, audio or device names.

`outputs/` is git-ignored (recordings contain faces). Landmark and audio
metadata files contain no images or sound.

## Settings

All tunables are in `follower/logic/config.py` (`Settings`):

| Setting | Default | Meaning |
|---|---|---|
| `stop_gesture` | `("PALM", "FIST")` | Stops following (while following). |
| `resume_gesture` | `("PALM", "SCISSORS")` | Resumes following (while stopped). |
| `draw_toggle_gesture` | `("FIST", "SCISSORS")` | Shows / hides the pose diagram (while following). |
| `mute_gesture` | `("THUMBS_UP",)` | One hand: mutes / unmutes the microphone (always). `None` = not listened for. |
| `hold_seconds` | `3.0` | How long a gesture must be held. |
| `hold_confirm` | `0.4` | How long it must be seen before the hold is shown / logged. |
| `release_seconds` | `0.5` | How long it must be gone ("hands down") before it's accepted again. |
| `dropout_grace` | `0.3` | Drop-out tolerated during a hold without restarting it. |
| `label_confirm_frames` / `label_confirm_seconds` | `2` / `0.1` | A hand's shown shape only changes once the new one is seen on this many frames over this long (no flicker). |
| `track_timeout` | `0.5` | How long a briefly lost hand keeps its identity. |
| `hand_near_body` | `3.0` | While following, a hand counts only within this many shoulder widths of the person's wrist. |
| `shoulders_per_hand` | `4.0` | Body-size estimate from hand size, used when the shoulders aren't visible. |
| `min_visibility` | `0.5` | Pose landmark visibility needed to use it. |
| `flash_seconds` | `1.5` | How long the banner shows. |
| `event_debounce` | `0.3` | A person must be found / lost this long before it's logged. |

Hand-shape thresholds (measured on recorded live sessions) are constants in
`follower/logic/gestures.py`: a finger is straight below 45° of bend and curled
above 80°; the thumb is tucked when its tip is within 0.35 hand-sizes of the
fingers' joints. A thumbs up needs the thumb tip at least 0.7 hand-sizes from
them, the thumb bent less than 45° and pointing within 60° of straight up
(measured on the real thumbs-ups in `detection_check`, `gesture_check` and
`voice_check`: 0.8-1.0 hand-sizes out, bent ~15-20°, within 50° of up -
mostly within 10°; a loose fist's thumb is 0.4-0.55 out).
MediaPipe confidence levels are arguments of
`MediaPipeDetector` in `follower/vision/detector.py`.

Voice: the phrases are `VoiceCommand` in `follower/logic/voice.py`. The
recognizer's acceptance threshold is `--voice-threshold` (default
`DEFAULT_MIN_SCORE = -3.5`); its pre-roll (0.3 s) and maximum utterance length
(5 s) are constants in `follower/audio/recognizer.py`. The speech detector's
settings - speech band (150-4000 Hz), start / continue levels (10 / 5 dB above
the noise floor), end after 0.45 s of quiet, noise floor = 20th percentile of
the last 4 s - are constants in `follower/audio/endpoint.py`. The loudness
window (0.25 s), audio block size and buffering are constants in
`follower/audio/listener.py`.

## How it works

Per frame:

1. **Input** (`follower/vision/capture.py`) - a camera frame (mirrored, stamped
   with session time), a video frame (stamped with its position in the video),
   or a frame of a landmark recording.
2. **Detection** (`follower/vision/detector.py`) - MediaPipe Pose (one person,
   tracked from frame to frame) and MediaPipe Hands (up to 4 hands, so one
   person's hands can't hide another's gesture). Pose runs on every frame, also
   while stopped, so recordings are complete. Two additions:
   - *Missed hands are recovered from the pose.* MediaPipe Hands often misses
     a closed hand or a smallish one. When the pose shows a raised wrist with no
     hand detected near it, a square around that wrist is cropped, enlarged and
     run through the hand model again (~20 ms, only while a hand is missing).
   - *Locking onto the person who resumed.* Until that person is found, pose
     detection sees only the band of the image around their gesturing hands
     (the rest is greyed out); after that, normal tracking follows them.
3. **Hand shapes** (`follower/logic/gestures.py`) - each hand is classified
   from 3-D finger-bend angles and the thumb's position (rotation-, scale- and
   aspect-ratio-independent); duplicate detections of one hand are merged; each
   hand is tracked between frames and its label smoothed (a single odd frame
   never changes it, and a stale label never counts towards a gesture).
4. **Decisions** (`follower/logic/tracking.py`) - which hands belong to the
   followed person; three hold-timers (stop / resume / show-hide), only the
   ones that make sense in the current state being active; following and
   pose-diagram state; who to lock onto after a resume.
5. **Reporting** - the action log (`follower/logic/actions.py`), drawing
   (`follower/vision/drawing.py`) and output files (`follower/vision/outputs.py`).

Voice runs alongside, on background threads (`follower/audio/`):

1. **Capture** (`listener.py`) - PortAudio (via `sounddevice`) delivers 0.1 s
   blocks from the microphone, at 16 kHz or - if the microphone can't do that -
   its own rate, resampled to 16 kHz.
2. **Speech detection** (`endpoint.py`) - the speech-band loudness of each
   30 ms frame against the room's noise floor decides where utterances start
   and end.
3. **Recognition** (`recognizer.py`) - each utterance (plus the 0.3 s before
   it, whose soft first sounds the detector misses) is decoded in one go by
   PocketSphinx against a grammar of only the four phrases, scored, and
   accepted or rejected. Speech longer than 5 s is ignored. A trace of noise
   is added before decoding, so stretches of exact digital silence (e.g. from
   a noise-suppressing headset) can't break it. (`pipeline.py`
   runs steps 2-3 and measures the loudness - the same code for live audio
   and for `python -m follower.audio.analyze`.)
4. **Metadata** - the results become the records of the `.audio.jsonl`
   format, stamped with the clock the camera frames use; the audio is dropped
   (or, with `--save-audio`, saved by `recording.py`).
5. **Into the loop** (`follower/vision/voice_feed.py`) - each frame takes the
   records stamped up to its own capture time; the commands among them go to
   the decision step (4 above), before that frame's gestures.
6. **Announcements** (`announcer.py`, `tts.py`) - each change the decision step
   reports is spoken, in an American English female voice, on a thread of its
   own, with the microphone ignored meanwhile. While the thumbs up has muted
   the microphone, step 1's audio goes no further (a `--save-audio` file gets
   silence).

Hand shapes, decisions and the action log (steps 3-4 of the first list), and
which announcement to make, are pure Python with no cv2 / mediapipe, which is
why recordings can be replayed and unit-tested anywhere.

## Code layout

| Path | What | Imports cv2 / mediapipe? |
|---|---|---|
| `follow_pose.py` | Entry point. | - |
| `follower/logic/` | Settings, hand-shape classification, hand tracking & smoothing, gesture hold-timers, voice commands, follow state, action log, landmark- and audio-file formats, finding recordings. | **No** - nor audio libraries (enforced by `tests/test_layering.py`) |
| `follower/audio/` | Microphone capture (background threads), speech detection, offline command recognition, spoken announcements, saving the audio (`--save-audio`), and the `analyze` debugging tool. Imports `sounddevice` / `pocketsphinx` / `soundfile` / espeak-ng only when they are used. | **No** |
| `follower/vision/` | Camera / video / replay input, MediaPipe inference, voice feeds for the loop, drawing, output files, main loop and CLI. | Yes |
| `tests/` | Test-only code: unit tests, synthetic landmarks and scenarios, the test-case generator. | Some |
| `tests/scenarios/` | Recorded live sessions used as app input and regression tests ([README](tests/scenarios/README.md)). | - |
| `setup_env.sh`, `requirements*.txt`, `requirements.lock` | Environment setup (see below). | - |
| `outputs/` | Generated files (git-ignored). | - |

### Environment

`./setup_env.sh` finds Python 3.12 (or installs it with `uv`, if available),
creates `.venv` (rebuilding it if it's missing, broken or the wrong version),
installs the exact versions in `requirements.lock` (falling back to the ranges
in the requirements files if those can't be installed), and checks the
imports - and reports whether voice commands and announcements will work
(never failing on that). Options: `--recreate` (rebuild from scratch),
`--no-lock`, `--runtime-only` (skip test dependencies),
`PYTHON=/path/to/python3.12`.

- `requirements.txt` - runtime: `mediapipe<0.10.30` (0.10.30 removed the
  `mp.solutions` API this app uses; on Python 3.12 this is 0.10.21),
  `opencv-contrib-python` (the OpenCV build mediapipe itself uses - installing
  `opencv-python` as well would clash), `numpy`; for voice, `pocketsphinx`
  5.0.x (5.1+ ships as source only; 5.0.4 has wheels for Linux x86_64, macOS
  and Windows x64 and is skipped elsewhere, leaving voice off) and
  `sounddevice` (needs PortAudio: `sudo apt install libportaudio2` on Linux);
  `soundfile`, to save / read MP3 and FLAC audio (`--save-audio`, `analyze`);
  `espeakng-loader` (espeak-ng, for the announcements - the tests also use it
  to speak to the recognizer).
- `requirements-dev.txt` - adds `pytest` and `scikit-image` (for the
  public-domain photo used in the real-MediaPipe test cases).
- `requirements.lock` - the known-good versions; regenerate with
  `./setup_env.sh --no-lock && .venv/bin/pip freeze` after changing requirements.

## Tests

```bash
python -m pytest                                   # everything (~5 min)
python -m pytest -m "not vision and not scenario and not audio"  # pure logic (+ fake-microphone) tests (~10 s)
python -m pytest -m scenario                       # the recordings in tests/scenarios/ (~2 min)
python -m pytest -m audio                          # speech recognition on synthetic speech (~20 s)
python -m tests.generate_cases                     # write every test case + its outputs to outputs/test_cases/
```

What's covered:

- **Pure logic** - hand-shape classification (rotation, scale, aspect ratio,
  fingers pointing at the camera, thumb rules), smoothing and duplicate
  handling, the hold-timers, which hands count, the follow / stop / resume /
  show-hide state machine, the action log, the landmark-file format, and that
  `follower/logic` never imports cv2 / mediapipe. The thumbs up: its shape
  (leaning, sideways / down, a finger out, a loose or bent thumb) and muting -
  the hold, unmuting, nothing heard while muted, whose hand counts
  (`test_gestures.py`, `test_mute.py`); in the app, a live session where the
  thumbs up mutes and unmutes, a command said while muted is ignored, the saved
  audio is silent meanwhile, and the session replays exactly
  (`test_voice_app.py`).
- **Synthetic scenarios** (`tests/cases.py`) - 13 scripted sessions (e.g. stop
  then another person resumes, too-short holds, drop-outs, bystanders,
  flickering labels, holding the show/hide gesture for 7 s), checked through
  the logic and replayed through the full app.
- **Vision** - capture, MediaPipe wrapper, hand recovery, locking onto the
  gesturer (real MediaPipe on two people), drawing, output files, recording
  with a simulated camera, and the CLI.
- **Voice** - the command vocabulary and how commands combine with gestures
  (`test_voice.py`); the `.audio.jsonl` format and its privacy guarantees
  (`test_audio_file.py`); the recognizer on synthetic speech - each command
  recognised, other speech rejected, results independent of block size, the
  pre-roll, resampling from 44.1 / 48 kHz microphones - and every way the
  microphone can be missing or fail (`test_audio.py`, with a fake
  `sounddevice`); and in the app: a live session recorded with a fake
  camera + microphone replays to the identical action log, nothing saved
  contains the microphone's name or audio, the no-microphone fallback, and the
  on-screen hints (`test_voice_app.py`). The speech detector in rooms and
  microphones modelled on a real session where it failed - five kinds of
  background noise x gain wander, DC offset, dropouts and clicks - must find
  every utterance and never get stuck (`test_endpoint.py`, `tests/rooms.py`),
  and the recognizer must hear every command in them (`test_audio.py`).
  Saving the audio: lined up with the first video frame, MP3 / FLAC / WAV and
  the WAV fallback (`test_recording.py`, `test_voice_app.py`); the analysis
  tool (`test_analyze.py`). Announcements: what is said when, every speech
  engine and failure, and - with a microphone that hears the speaker - that
  the app doesn't hear itself (`test_announcer.py`, `test_voice_app.py`).
  `tests/conftest.py` keeps the whole suite off your real microphone and
  speakers, and registers the test markers (`vision`, `scenario`, `audio`) -
  so they're known however pytest is started (`test_markers.py`).
- **Recorded live sessions** (`tests/scenarios/`) - five real webcam sessions,
  two of them with the microphone (`gesture_check`: every gesture including
  the thumbs up; `voice_check`: every voice command, muting and unmuting).
  Each is replayed through the full app - landmarks and voice metadata
  together - and checked against its `.expected.json`, and against the action
  log written live while it was recorded (must match exactly, to the
  millisecond). Also checked on this real data: nothing was captured while
  the microphone was muted, and `detection_check`'s four thumbs-ups are
  recognised but too short to mute.

`python -m tests.generate_cases` writes each case's input, expected result and
the app's outputs (action log, annotated video) to `outputs/test_cases/`, with
a `SUMMARY.md` of expected vs. detected results.

## Limitations

- **One person at a time.** MediaPipe's Pose model tracks a single person. If
  the followed person leaves, whoever is detected next is followed.
- **Locking onto the gesturer is best-effort.** It finds the person whose body
  is in the band around the gesturing hands; if someone else stands in that
  band it may pick them, and if nobody is found there within 30 frames (1 s at
  30 fps, ~3 s at 10 fps) it falls back to whoever is detected.
- **Hand ownership is by distance.** A bystander standing right next to the
  followed person (within 3 shoulder widths of their wrists) can still stop it.
- **While stopped, two people's hands can combine** (e.g. one shows a palm, the
  other scissors) to resume.
- **Speed.** Pose + hands run on the CPU; live sessions have been recorded at
  ~8-10 fps. Recovering a missed hand costs ~20 ms per hand while it's missing.
  Timing stays correct at any frame rate.
- **Voice: English only, four fixed phrases**, said on their own. Accuracy was
  measured on synthetic speech only (see [Voice commands](#voice-commands));
  near-misses ("stopped following", "showing skeleton") can occasionally
  trigger it; with some accents "start following" can be heard as "stop
  following" (harmless when already stopped, otherwise say it again). Loud
  background noise (speech less than ~12 dB above it) and far-away microphones
  make recognition worse; a headset helps. While a TV or a conversation goes
  on without pauses, commands can't be picked out of it.
- **Voice needs PortAudio and a pocketsphinx wheel** - on Linux ARM (e.g. a
  Raspberry Pi) pocketsphinx has no wheel, so voice is off there.
- **Commands said while an announcement plays are ignored** (so the app doesn't
  hear itself) - wait for it to finish.
- **"start following" can't lock onto the speaker** - it follows whoever is most
  prominent, like the start of a session.
- **Setup script is bash** (Linux / macOS). On Windows, create a Python 3.12
  venv and `pip install -r requirements-dev.txt -c requirements.lock` by hand.

## Troubleshooting

- **"No camera available ... looking for recorded scenarios"** - no camera
  delivered a frame at that index; try `--camera 1`, or check permissions.
- **No window appears** - without a display (e.g. SSH) the app runs headless
  and prints events; use `--annotate` to save what the window would show.
- **`ImportError: libGL.so.1`** (Linux) - install OpenCV's system libraries,
  e.g. `sudo apt install libgl1 libglib2.0-0`.
- **`module 'mediapipe' has no attribute 'solutions'`** - mediapipe 0.10.30 or
  newer is installed; re-run `./setup_env.sh --recreate`.
- **A scenario test says the replay differs from the live session** - the
  gestures or their settings changed since it was recorded; re-record it.
- **No announcements** - the console says why (`Announcements: off - ...`):
  usually no speaker / PortAudio (`sudo apt install libportaudio2` on Linux)
  or espeak-ng missing (`pip install espeakng-loader`). On macOS check the
  output volume; `say hello` in a terminal should speak.
- **`PytestUnknownMarkWarning: Unknown pytest.mark.vision`** - from an older
  version, where the markers were only registered in `pytest.ini`, which
  pytest skips when started outside this folder (e.g. from its parent, or by
  an IDE whose workspace is one). They are now registered in
  `tests/conftest.py`.
- **`MIC OFF` / "Voice commands: off - ..."** - the console says why:
  - *PortAudio library not found* - `sudo apt install libportaudio2` (Linux).
  - *no microphone found* / *cannot open ...* - check it's plugged in and not
    in use; pick another with `--mic` (see `--list-mics`).
  - *the speech recognizer is not installed* - `pip install
    'pocketsphinx>=5.0.4,<5.1'` (no wheel on Linux ARM).
  - *the microphone stopped delivering audio* - it was unplugged or taken by
    another program mid-session; restart to use voice again.
- **Voice commands are missed (e.g. only the first one works)** - look at what
  was heard: `python -m follower.audio.analyze outputs/NAME/NAME.audio.jsonl`
  (from a `--record` session). It shows a timeline of when speech was
  detected and every command / rejection with its score, and warns about the
  two typical problems:
  - *speech almost all the time* / *rejections that ran into the 5 s limit* -
    the speech detector took the room for speech, so utterances never ended
    and nothing was decoded (a lower `--voice-threshold` can't help with
    this). The current detector was rebuilt for exactly this; if it still
    happens, record with `--save-audio` and share the `.mp3` + `.actions.txt`.
  - *rejected, closest "..." with a score just below the threshold* - lower
    `--voice-threshold` a little (e.g. `-4`), or speak the phrase on its own,
    with a pause before and after, closer to the microphone.
  - *nothing at all when you spoke* - the level bar should move; check the
    microphone (`--list-mics`, `--mic`) and its input volume.
- **The level bar doesn't move (macOS)** - give the terminal microphone access:
  System Settings > Privacy & Security > Microphone.
- **Commands fire when nobody said them** - raise `--voice-threshold` (e.g.
  `-3`), or use `--no-voice`.
