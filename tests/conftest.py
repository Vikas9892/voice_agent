"""Shared fixtures."""

import sys
from unittest.mock import MagicMock

import pytest


@pytest.fixture(autouse=True)
def fake_sounddevice(monkeypatch):
    """Replace sounddevice so tests run on machines with no audio device.

    Importing the real module raises on CI runners, so it is never imported.
    """
    fake = MagicMock(name="sounddevice")
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return fake
