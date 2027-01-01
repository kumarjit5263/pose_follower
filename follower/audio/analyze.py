"""Look at what the voice recognizer heard - for debugging voice commands.

    python -m follower.audio.analyze outputs/s/s.mp3            # re-run recognition on a recording
    python -m follower.audio.analyze outputs/s/s.mp3 --threshold -3 --write outputs/s/s.audio.jsonl
    python -m follower.audio.analyze outputs/s/s.audio.jsonl    # summarise what was heard live

A recording (``--record NAME --save-audio``: .mp3 / .flac / .wav) is run
through exactly the pipeline the live app uses (``AudioPipeline``), and every
utterance is listed: when, how long, accepted or why not, the closest command
and its score - plus a timeline of when speech was detected. ``--write`` saves
the result as an ``.audio.jsonl``; put it next to the session's
``.landmarks.jsonl`` and replaying that (``follow_pose.py --video ...``) runs
the whole session again with the current recognizer and threshold. (The
recording starts at session time 0, so times line up.)

An ``.audio.jsonl`` on its own (no sound) still shows the speech timeline,
loudness, and each command / rejection - enough to see e.g. that speech was
detected almost all the time (the detector latched onto room noise) or that
every utterance ran into the 5 s limit.
"""
import argparse
import sys
import wave
from pathlib import Path
from typing import List, Tuple

import numpy as np

from follower.logic import AudioFile, AudioFileWriter, is_audio_file
from follower.logic.audio_file import COMMAND, LEVEL, REJECTED

from .pipeline import LEVEL_WINDOW, AudioPipeline
from .recognizer import DEFAULT_MIN_SCORE, MAX_UTTERANCE_SECONDS, SAMPLE_RATE, \
    CommandRecognizer, engine_name


def read_audio(path) -> Tuple[np.ndarray, int]:
    """(mono float samples on the int16 scale, sample rate) of an audio file."""
    path = Path(path)
    try:
        import soundfile as sf
        x, rate = sf.read(str(path), dtype="float64", always_2d=True)
        return x.mean(axis=1) * 32768.0, rate
    except ImportError:
        if path.suffix.lower() != ".wav":
            raise SystemExit(f"reading {path.suffix} needs the soundfile package "
                             "(pip install soundfile)")
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise SystemExit("only 16-bit WAV can be read without the soundfile package")
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float64)
        x = x.reshape(-1, w.getnchannels()).mean(axis=1)
        return x, w.getframerate()


def to_16k(x: np.ndarray, rate: int) -> np.ndarray:
    if rate != SAMPLE_RATE:
        from .listener import Resampler
        x = Resampler(rate)(x)
    return np.clip(np.round(x), -32768, 32767).astype("<i2")


def analyze_audio(x16k: np.ndarray, min_score: float = DEFAULT_MIN_SCORE, block: float = 0.1):
    """Run the live pipeline over 16 kHz samples. Returns (pipeline, records),
    records stamped with their position in the audio (seconds)."""
    holder = {}
    pipeline = AudioPipeline(CommandRecognizer(min_score=min_score),
                             stamp=lambda: holder["p"].seconds, keep_utterances=True)
    holder["p"] = pipeline
    records = []
    n = int(block * SAMPLE_RATE)
    for i in range(0, len(x16k), n):
        records += pipeline.feed(x16k[i:i + n])
    records += pipeline.finish()
    return pipeline, records


def _fmt(t: float) -> str:
    m, s = divmod(max(t, 0.0), 60)
    return f"{int(m):02d}:{s:04.1f}"


def timeline(levels, per_row: float = 15.0) -> List[str]:
    """One character per level window: '#' speech detected, '.' not."""
    if not levels:
        return []
    width = max(1, int(round(per_row / LEVEL_WINDOW)))
    rows = []
    for i in range(0, len(levels), width):
        chunk = levels[i:i + width]
        rows.append(f"  {_fmt(chunk[0].t - LEVEL_WINDOW)}  "
                    + "".join("#" if r.speech else "." for r in chunk))
    return rows


def summary_lines(records, duration: float) -> List[str]:
    levels = [r for r in records if r.type == LEVEL]
    lines = []
    if levels:
        dbs = np.array([r.db for r in levels])
        speech = np.mean([r.speech for r in levels])
        lines.append(f"loudness     quietest 10%: {np.percentile(dbs, 10):.0f} dBFS, "
                     f"median {np.median(dbs):.0f}, loudest 10%: {np.percentile(dbs, 90):.0f}")
        lines.append(f"speech       detected in {100 * speech:.0f}% of the time")
        if speech > 0.7:
            lines.append("             !! speech almost all the time - the detector may be "
                         "taking background noise for speech")
    commands = [r for r in records if r.type == COMMAND]
    rejected = [r for r in records if r.type == REJECTED]
    long_ = [r for r in rejected if r.duration >= MAX_UTTERANCE_SECONDS]
    lines.append(f"utterances   {len(commands) + len(rejected)}: {len(commands)} command(s), "
                 f"{len(rejected)} rejected ({len(long_)} ran into the "
                 f"{MAX_UTTERANCE_SECONDS:g} s limit)")
    if long_ and len(long_) >= max(1, len(rejected) // 2):
        lines.append("             !! most rejections were over-long 'utterances': speech never "
                     "seemed to end (background noise?)")
    return lines


def report_recording(path, min_score: float, write=None) -> int:
    x, rate = read_audio(path)
    duration = len(x) / rate
    pipeline, records = analyze_audio(to_16k(x, rate), min_score)
    det = pipeline.recognizer.detector
    print(f"{Path(path).name}: {duration:.1f} s, {rate} Hz -> 16 kHz mono; "
          f"{engine_name()}; threshold {min_score:g}")
    for line in summary_lines(records, duration):
        print(line)
    if det.floor_db is not None:
        print(f"noise floor  {det.floor_db:.0f} dB in the speech band at the end; speech "
              f"starts {det.start_db:g} dB above it")
    print("\nspeech timeline (# = speech, one mark per 0.25 s):")
    print("\n".join(timeline([r for r in records if r.type == LEVEL])))
    print(f"\n  {'#':>2}  {'from':>7}  {'to':>7}  {'long':>5}  {'result':<34} score")
    for n, u in enumerate(pipeline.utterances, 1):
        if u.command is not None:
            result = f'COMMAND "{u.command.phrase}"'
        elif u.duration >= MAX_UTTERANCE_SECONDS:
            result = f"rejected - over {MAX_UTTERANCE_SECONDS:g} s"
        elif u.closest is None:
            result = "rejected - not like any command"
        else:
            result = f'rejected - closest "{u.closest.phrase}"'
        score = f"{u.score:.2f}" if u.score is not None else "-"
        print(f"  {n:>2}  {_fmt(u.start):>7}  {_fmt(u.start + u.duration):>7}  "
              f"{u.duration:4.1f}s  {result:<34} {score}")
    if write:
        with AudioFileWriter(write, source=f"analysis of {Path(path).name}", kind="recording",
                             window=LEVEL_WINDOW, sample_rate=SAMPLE_RATE,
                             recognizer=engine_name(), min_score=min_score) as w:
            w.write_all(records)
        print(f"\nwrote {write}")
    return 0


def report_metadata(path) -> int:
    f = AudioFile(path)
    records = list(f.records())
    levels = [r for r in records if r.type == LEVEL]
    duration = levels[-1].t if levels else 0.0
    print(f"{Path(path).name}: voice metadata, {duration:.1f} s; recognizer: "
          f"{f.header.get('recognizer', '?')}; threshold {f.header.get('min_score', '?')}")
    for line in summary_lines(records, duration):
        print(line)
    print("\nspeech timeline (# = speech, one mark per 0.25 s):")
    print("\n".join(timeline(levels)))
    print(f"\n  {'at':>7}  result")
    for r in records:
        if r.type == COMMAND:
            print(f"  {_fmt(r.t):>7}  COMMAND \"{r.command.phrase}\" (score {r.score:.2f})")
        elif r.type == REJECTED:
            why = (f"over {MAX_UTTERANCE_SECONDS:g} s" if r.duration >= MAX_UTTERANCE_SECONDS
                   else f'closest "{r.command.phrase}" (score {r.score:.2f})' if r.command
                   else "not like any command")
            print(f"  {_fmt(r.t):>7}  rejected {r.duration:.1f} s of speech - {why}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m follower.audio.analyze",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("file", type=Path, help="a recording (.mp3 / .flac / .wav) or an .audio.jsonl")
    p.add_argument("--threshold", type=float, default=DEFAULT_MIN_SCORE, metavar="SCORE",
                   help=f"acceptance threshold to analyse with (default {DEFAULT_MIN_SCORE:g})")
    p.add_argument("--write", type=Path, metavar="OUT.audio.jsonl",
                   help="save the analysis as voice metadata (recordings only)")
    args = p.parse_args(argv)
    if not args.file.is_file():
        print(f"no such file: {args.file}", file=sys.stderr)
        return 1
    if is_audio_file(args.file):
        return report_metadata(args.file)
    try:
        return report_recording(args.file, args.threshold, args.write)
    except ImportError:
        print("re-running recognition needs pocketsphinx (pip install 'pocketsphinx>=5.0.4,<5.1')",
              file=sys.stderr)
        return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:       # e.g. piped into `head`
        sys.exit(0)
