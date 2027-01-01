"""Test-suite setup, wherever pytest is started from.

- Registers the custom markers. (Defined here rather than in pytest.ini:
  pytest only reads pytest.ini when it is started inside this project, e.g.
  not when run from a parent folder or by an IDE whose workspace is one - and
  then every marked test gave an "Unknown pytest.mark.vision" warning.)
- Keeps the test suite off the real microphone and speakers: in the app
  (``follower.vision.app``), voice input defaults to a fake audio system with
  no microphone, and spoken announcements are off, so a test run never
  listens to or talks to the room (and behaves the same on machines with and
  without audio devices). Tests that exercise voice install their own fakes.
"""
import sys

import pytest

MARKERS = {
    "vision": "needs cv2 + mediapipe installed",
    "scenario": "runs the full pipeline on every recording in tests/scenarios",
    "audio": "needs pocketsphinx (speech recognition) and espeakng-loader (synthetic speech)",
}


def pytest_configure(config):
    for name, description in MARKERS.items():
        config.addinivalue_line("markers", f"{name}: {description}")


@pytest.fixture(autouse=True)
def fresh_sounddevice_import(monkeypatch):
    """``import_sounddevice`` remembers a failed import; start each test afresh."""
    listener = sys.modules.get("follower.audio.listener")
    if listener is not None:
        monkeypatch.setattr(listener, "_import_failure", None)


@pytest.fixture(autouse=True)
def no_real_microphone_or_speaker(monkeypatch):
    app = sys.modules.get("follower.vision.app")   # only loaded by tests that use the app
    if app is None:
        return
    from follower.audio.listener import VoiceListener
    from tests.fake_audio import FakeSoundDevice, RecordingAnnouncer

    monkeypatch.setattr(app, "VoiceListener", lambda **kw: VoiceListener(
        backend=FakeSoundDevice(no_devices=True), **kw))
    monkeypatch.setattr(app, "Announcer", RecordingAnnouncer)
