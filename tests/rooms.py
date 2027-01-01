"""Test-only: synthetic rooms and microphones, for the voice tests.

Modelled on a real session that failed (room noise ~-55 dBFS, speech
~-29..-38 dBFS per 0.25 s, and a speech detector that latched onto the room
noise): background noise of several colours, plus real-microphone effects -
slow gain wander (fan speed / automatic gain control), DC offset, brief
dropouts and clicks - any of which could break the old detector.
"""
import numpy as np

SR = 16000
NOISES = ("white", "pink", "brown", "fan", "hum")
EFFECTS = ("agc", "dc", "dropouts", "clicks")


def colored(n: int, kind: str, rng) -> np.ndarray:
    """Unit-RMS noise of a given colour."""
    w = rng.normal(0, 1, n)
    if kind == "white":
        x = w
    elif kind == "hum":                      # mains hum + harmonics + a little pink
        t = np.arange(n) / SR
        x = sum(np.sin(2 * np.pi * 60 * k * t + k) / k for k in range(1, 8)) \
            + 0.3 * colored(n, "pink", rng)
    else:
        f = np.fft.rfftfreq(n, 1 / SR)
        f[0] = f[1]
        spec = np.fft.rfft(w)
        if kind == "pink":
            spec /= np.sqrt(f)
        elif kind == "brown":
            spec /= f
        elif kind == "fan":                  # low rumble + some broadband
            spec *= 1 / (1 + (f / 300) ** 2) + 0.05
        else:
            raise ValueError(kind)
        x = np.fft.irfft(spec, n)
    return x / np.sqrt(np.mean(x ** 2))


def degrade(x, effect: str, seed: int = 1) -> np.ndarray:
    """A real-microphone effect on top of a room recording."""
    rng = np.random.default_rng(seed)
    x = np.array(x, float)
    n = len(x)
    t = np.arange(n) / SR
    if effect == "agc":            # +-6 dB gain wander
        x *= 10 ** (6 * np.sin(2 * np.pi * 0.3 * t) / 20)
    elif effect == "dc":
        x += 800
    elif effect == "dropouts":     # 30 ms near-silent gaps every 2 s
        for s in range(int(0.7 * SR), n, 2 * SR):
            x[s:s + 480] *= 0.01
    elif effect == "clicks":       # keyboard / mouse clicks, 3 per second
        for s in rng.integers(0, n - 200, size=int(n / SR * 3)):
            x[s:s + 150] += rng.normal(0, 3000, 150) * np.exp(-np.arange(150) / 30)
    elif effect is not None:
        raise ValueError(effect)
    return np.clip(x, -32768, 32767)


def room(sounds, kind: str, noise_db: float = -55.0, sound_db: float = -33.0, seed: int = 0,
         total: float = None):
    """Background noise ``kind`` at ``noise_db`` (RMS, dBFS) with ``sounds`` -
    [(start_seconds, samples), ...] - mixed in, each scaled so its active part
    is at ``sound_db``. Returns (samples, [(start, end), ...])."""
    rng = np.random.default_rng(seed)
    end = max(t + len(s) / SR for t, s in sounds) + 3 if total is None else total
    assert total is not None or sounds, "give the length of a room with no sounds"
    n = int(end * SR)
    x = colored(n, kind, rng) * 32768 * 10 ** (noise_db / 20)
    spans = []
    for t, s in sounds:
        s = np.asarray(s, float)
        active = s[np.abs(s) > 0.05 * np.abs(s).max()]
        s = s * (32768 * 10 ** (sound_db / 20)) / np.sqrt(np.mean(active ** 2))
        i = int(t * SR)
        x[i:i + len(s)] += s[: n - i]
        spans.append((t, t + len(s) / SR))
    return x, spans


def babble(seconds: float, seed: int = 0) -> np.ndarray:
    """Speech-like sound without speech: noise in the speech band, switched on and
    off like syllables (~4 per second). For detector tests that don't need words."""
    rng = np.random.default_rng(seed)
    n = int(seconds * SR)
    f = np.fft.rfftfreq(n, 1 / SR)
    spec = np.fft.rfft(rng.normal(0, 1, n))
    spec[(f < 300) | (f > 3000)] = 0
    x = np.fft.irfft(spec, n)
    t = np.arange(n) / SR
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 4 * t)    # syllable rhythm, never silent
    return x * envelope / np.sqrt(np.mean(x ** 2))
