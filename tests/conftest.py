"""Shared fixtures."""

import pytest


@pytest.fixture(autouse=True)
def silent_audio_output(monkeypatch):
    """Stub speaker output so tests run on machines with no audio device."""
    try:
        import sounddevice as sd
    except (ImportError, OSError):
        return
    for name in ("play", "wait", "stop"):
        monkeypatch.setattr(sd, name, lambda *args, **kwargs: None)
