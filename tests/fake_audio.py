"""Test-only: a stand-in for the ``sounddevice`` module.

``FakeSoundDevice(samples)`` has one microphone that "hears" ``samples`` (16-bit
scale floats or ints) block by block on its own thread, like PortAudio's
callback thread - in real time by default (``speed`` > 1 plays faster). After
the samples it keeps delivering silence, unless ``then="stop"`` (the
microphone goes away).

It also has a speaker (``OutputStream``) that records what is played and takes
as long as playing it would. With ``echo=True`` the microphone hears what the
speaker plays - to test that the app doesn't hear its own announcements.
"""
import threading
import time
from types import SimpleNamespace

import numpy as np


class FakeStream:
    def __init__(self, mic, samplerate, blocksize, device, channels, dtype, callback):
        assert channels == 1 and dtype == "int16"
        self.mic, self.rate, self.block, self.callback = mic, samplerate, blocksize, callback
        self.active = False
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self.mic.fail_on_open:
            raise self.mic.fail_on_open
        self.active = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        mic = self.mic
        period = self.block / self.rate
        start = mic.stream_started = time.monotonic()
        n = 0
        while not self._stop.is_set():
            with mic.lock:
                i = mic.position
                if i >= len(mic.buffer) and mic.then == "stop":
                    break
                chunk = mic.buffer[i:i + self.block]
                mic.position = i + self.block
            if len(chunk) < self.block:
                chunk = np.concatenate([chunk, np.zeros(self.block - len(chunk))])
            chunk = np.clip(np.round(chunk), -32768, 32767).astype("<i2")
            n += 1
            self.callback(chunk.tobytes(), self.block, None, SimpleNamespace(input_overflow=False))
            self.mic.blocks_delivered += 1
            time.sleep(max(0.0, start + n * period / self.mic.speed - time.monotonic()))
        self.active = False

    def abort(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1)
        self.active = False

    def close(self):
        self.abort()
        self.mic.closed = True


class FakeOutputStream:
    def __init__(self, device, samplerate, channels, dtype):
        assert channels == 1 and dtype == "int16"
        self.device, self.rate, self.latency = device, samplerate, 0.01

    def write(self, x):
        x = np.asarray(x).reshape(-1)
        self.device.played.append((self.rate, x.copy()))
        self.device.hear(x, self.rate)
        time.sleep(len(x) / self.rate / self.device.speed)      # playing takes this long

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


class FakeSoundDevice:
    """Module-like: query_devices / check_input_settings / RawInputStream /
    check_output_settings / OutputStream / default."""

    def __init__(self, samples=(), rate=16000, name="Test Mic", speed=1.0, then="silence",
                 fail_on_open=None, no_devices=False, echo=False, output_rates=None,
                 no_output=False):
        """``samples`` at ``rate`` Hz - the only rate this microphone supports.
        ``output_rates``: sample rates the speaker accepts (default: any)."""
        self.samples, self.rate, self.name = samples, rate, name
        self.speed, self.then = speed, then
        self.buffer = np.asarray(samples, float).copy()   # what the microphone will hear
        self.position = 0                                 # next sample it delivers
        self.lock = threading.Lock()
        self.echo, self.output_rates, self.no_output = echo, output_rates, no_output
        self.played = []                                  # (rate, samples) sent to the speaker
        self.fail_on_open, self.no_devices = fail_on_open, no_devices
        self.default = SimpleNamespace(device=(-1, -1) if no_devices else (0, 1))
        self.blocks_delivered = 0
        self.stream_started = None        # time.monotonic() of the first block
        self.closed = False
        self.opened_rate = None

    def _devices(self):
        devices = [] if self.no_devices else \
            [{"name": self.name, "max_input_channels": 1, "max_output_channels": 0,
              "default_samplerate": self.rate}]
        if not self.no_output:
            devices.append({"name": "Speakers", "max_input_channels": 0,
                            "max_output_channels": 2, "default_samplerate": 48000})
        return devices

    def query_devices(self, device=None, kind=None):
        devices = self._devices()
        if kind is None and device is None:
            return devices
        if device is None:
            key = "max_output_channels" if kind == "output" else "max_input_channels"
            found = [d for d in devices if d[key] > 0]
            if not found:
                raise ValueError(f"No {kind} device matching")   # what sounddevice raises
            return found[0]
        if isinstance(device, int) and 0 <= device < len(devices):
            return devices[device]
        if isinstance(device, str) and any(device.lower() in d["name"].lower() for d in devices):
            return next(d for d in devices if device.lower() in d["name"].lower())
        raise ValueError(f"No input device matching {device!r}")

    def check_input_settings(self, device=None, samplerate=None, channels=None, dtype=None):
        if samplerate != self.rate:
            raise ValueError("Invalid sample rate")

    def check_output_settings(self, device=None, samplerate=None, channels=None, dtype=None):
        if self.output_rates is not None and samplerate not in self.output_rates:
            raise ValueError("Invalid sample rate")

    def OutputStream(self, samplerate, channels, dtype, device=None):
        self.check_output_settings(samplerate=samplerate)
        return FakeOutputStream(self, samplerate, channels, dtype)

    def hear(self, x, rate):
        """With ``echo``: the microphone picks up ``x`` (played at ``rate``) from now on."""
        if not self.echo:
            return
        n = int(round(len(x) * self.rate / rate))
        y = np.interp(np.arange(n) * rate / self.rate, np.arange(len(x)), np.asarray(x, float))
        with self.lock:
            start = self.position + int(0.02 * self.rate)           # ~20 ms through the air
            if len(self.buffer) < start + n:
                self.buffer = np.concatenate([self.buffer, np.zeros(start + n - len(self.buffer))])
            self.buffer[start:start + n] += 0.5 * y

    def RawInputStream(self, samplerate, blocksize, device, channels, dtype, callback):
        self.opened_rate = samplerate
        if samplerate != self.rate:
            raise ValueError("Invalid sample rate")
        return FakeStream(self, samplerate, blocksize, device, channels, dtype, callback)


class RecordingAnnouncer:
    """Stands in for ``Announcer``: remembers what it was asked to say, plays nothing."""

    def __init__(self, on_play=None, **kw):
        self.on_play = on_play
        self.said = []
        self.closed = False
        self.active = True

    def start(self):
        return self

    def say(self, text):
        self.said.append(text)

    def status_change(self):
        return None

    def close(self):
        self.closed = True
