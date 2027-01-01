"""Live voice commands: microphone capture and offline speech recognition.

- ``recognizer``  PocketSphinx restricted to the four command phrases, with a
                  confidence threshold so other speech is rejected.
- ``listener``    captures the microphone (sounddevice / PortAudio) on
                  background threads, runs the recognizer, and hands the
                  results to the main loop as privacy-safe metadata records.

Everything here is optional at runtime: if the libraries, a microphone or the
audio system are missing, the listener reports why and the app carries on
with gestures only. Heavy imports (pocketsphinx, sounddevice) happen lazily,
so importing this package never fails. No cv2 / mediapipe.
"""
