"""Test-only: synthetic speech for the voice tests (no microphone needed).

Uses the app's espeak-ng synthesiser (``follower.audio.tts``). Synthetic
voices are harder for the recognizer than real ones, which makes them a
conservative test.
"""
import numpy as np

from follower.audio import tts

SAMPLE_RATE = 16000


def available() -> bool:
    return tts.available()


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    """Band-limited resampling (scipy ships with scikit-image, a dev dependency)."""
    from scipy.signal import resample_poly
    g = np.gcd(src, dst)
    return resample_poly(np.asarray(x, float), dst // g, src // g)


def speak(text: str, voice: str = "en-us", rate: int = 160, pitch: int = 50,
          sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """``text`` spoken by espeak-ng, as float samples (int16 scale) at ``sample_rate``."""
    x, src = tts.synthesize(text, voice, rate, pitch)
    return resample(x, src, sample_rate)


def to_pcm(x: np.ndarray) -> bytes:
    return np.clip(np.round(x), -32768, 32767).astype("<i2").tobytes()


def build_stream(script, sample_rate: int = SAMPLE_RATE, noise: float = 150.0, seed: int = 0,
                 tail: float = 1.5):
    """A continuous recording: ``script`` is [(start_seconds, text), ...] in order.

    Returns (float samples, [(start, end, text), ...]) with light background noise.
    """
    rng = np.random.default_rng(seed)
    parts, spans, t = [], [], 0.0
    for start, text in script:
        if start < t:
            raise ValueError(f"{text!r} at {start} s overlaps the previous utterance")
        parts.append(np.zeros(int(round((start - t) * sample_rate))))
        s = speak(text, sample_rate=sample_rate)
        parts.append(s)
        spans.append((start, start + len(s) / sample_rate, text))
        t = start + len(s) / sample_rate
    parts.append(np.zeros(int(tail * sample_rate)))
    x = np.concatenate(parts)
    return x + rng.normal(0, noise, x.size), spans
