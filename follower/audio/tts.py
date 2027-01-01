"""Speech synthesis with espeak-ng, offline.

The ``espeakng-loader`` wheel bundles the espeak-ng library and its voice
data; it is driven through ctypes. Used for the spoken announcements (and, by
the tests, to produce speech without a microphone).
"""
import ctypes
import threading
from typing import Tuple

import numpy as np

_lock = threading.Lock()          # espeak-ng is one global engine
_state = {}
_CALLBACK = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int,
                             ctypes.c_void_p)
_AUDIO_OUTPUT_SYNCHRONOUS = 2     # synthesise on the calling thread (reproducible)
_ESPEAK_RATE, _ESPEAK_PITCH = 1, 3


@_CALLBACK
def _collect(wav, n, _events):
    if n > 0:
        _state["chunks"].append(np.ctypeslib.as_array(wav, shape=(n,)).copy())
    return 0


def _engine():
    """Initialise espeak-ng once. Raises ImportError / OSError if it's unavailable."""
    if "lib" not in _state:
        import espeakng_loader
        lib = ctypes.cdll.LoadLibrary(espeakng_loader.get_library_path())
        rate = lib.espeak_Initialize(_AUDIO_OUTPUT_SYNCHRONOUS, 0,
                                     espeakng_loader.get_data_path().encode(), 0)
        if rate <= 0:
            raise OSError("espeak-ng failed to initialise")
        lib.espeak_SetSynthCallback(_collect)
        _state.update(lib=lib, rate=rate, chunks=[])
    return _state["lib"]


def available() -> bool:
    try:
        with _lock:
            _engine()
        return True
    except (ImportError, OSError):
        return False


def synthesize(text: str, voice: str = "en-us", rate: int = 160,
               pitch: int = 50) -> Tuple[np.ndarray, int]:
    """``text`` spoken by espeak-ng: (int16 samples, sample rate). ``rate`` in words
    per minute, ``pitch`` 0-100. Raises ImportError / OSError if unavailable.

    The samples vary very slightly from one call to the next (espeak-ng's own
    timing jitter), even for the same text and voice."""
    with _lock:
        lib = _engine()
        lib.espeak_SetVoiceByName(voice.encode())
        lib.espeak_SetParameter(_ESPEAK_RATE, rate, 0)
        lib.espeak_SetParameter(_ESPEAK_PITCH, pitch, 0)
        _state["chunks"] = []
        data = text.encode() + b"\0"
        lib.espeak_Synth(data, len(data), 0, 0, 0, 0, None, None)
        lib.espeak_Synchronize()
        chunks = _state["chunks"]
        x = np.concatenate(chunks) if chunks else np.zeros(0, np.int16)
        return x.astype(np.int16), _state["rate"]
