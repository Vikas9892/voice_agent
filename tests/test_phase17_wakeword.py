import time
from unittest.mock import AsyncMock, MagicMock
import numpy as np
import pytest

from app.audio.wakeword import (
    WakeResult,
    WakeWordConfig,
    WakeWordDetector,
    synthesize_chime,
)
from app.conversation.orchestrator import StreamingVoiceOrchestrator
from app.conversation.state import TurnState


def test_wakeword_config_defaults_and_serialization():
    cfg = WakeWordConfig()
    assert not cfg.enabled
    assert cfg.wake_phrase == "hey voice"
    assert cfg.sensitivity == 0.5
    assert cfg.timeout_seconds == 8.0

    d = cfg.to_dict()
    assert d["enabled"] is False
    assert d["wake_phrase"] == "hey voice"

    restored = WakeWordConfig.from_dict({
        "enabled": True,
        "wake_phrase": "JARVIS",
        "sensitivity": 0.8,
        "timeout_seconds": 12.0,
    })
    assert restored.enabled is True
    assert restored.wake_phrase == "jarvis"
    assert restored.sensitivity == 0.8
    assert restored.timeout_seconds == 12.0


def test_wakeword_detect_matching():
    detector = WakeWordDetector(WakeWordConfig(enabled=True, wake_phrase="hey voice"))

    # Direct match with command
    res1 = detector.detect("Hey voice, what is the weather today?")
    assert res1.detected is True
    assert res1.matched_phrase == "hey voice"
    assert "what is the weather today" in res1.command

    # Match with punctuation and capitalization
    res2 = detector.detect("HEY, VOICE!")
    assert res2.detected is True
    assert res2.command == ""

    # Negative match
    res3 = detector.detect("Tell me a funny joke about computers.")
    assert res3.detected is False
    assert res3.command == "Tell me a funny joke about computers."

    # Single-word phrase (e.g. computer)
    detector.update_config(wake_phrase="computer")
    res4 = detector.detect("Computer, calculate 42 times 10.")
    assert res4.detected is True
    assert "calculate 42 times 10" in res4.command


def test_wakeword_state_and_timeouts():
    cfg = WakeWordConfig(enabled=True, timeout_seconds=0.2)
    detector = WakeWordDetector(cfg)

    # Initial state is dormant / standby
    assert detector.is_awake() is False
    assert detector.time_until_sleep() == 0.0

    # Wake up
    detector.trigger_wake()
    assert detector.is_awake() is True
    assert detector.time_until_sleep() > 0.0

    # Sleep explicitly
    detector.sleep()
    assert detector.is_awake() is False

    # Timeout expiration
    detector.trigger_wake()
    assert detector.is_awake() is True
    time.sleep(0.25)
    assert detector.is_awake() is False


def test_should_process_turn_logic():
    cfg = WakeWordConfig(enabled=True, wake_phrase="hey voice", timeout_seconds=5.0)
    detector = WakeWordDetector(cfg)

    # In STANDBY: unrelated speech ignored
    allow, cmd, is_wake = detector.should_process_turn("Good morning everyone.")
    assert allow is False
    assert is_wake is False

    # In STANDBY: wake phrase alone wakes agent up without running command
    allow, cmd, is_wake = detector.should_process_turn("Hey voice!")
    assert allow is False
    assert is_wake is True
    assert detector.is_awake() is True

    # While AWAKE: follow-up command proceeds without repeating wake phrase
    allow, cmd, is_wake = detector.should_process_turn("What is the current time?")
    assert allow is True
    assert cmd == "What is the current time?"
    assert is_wake is False

    # Sleep again
    detector.sleep()

    # In STANDBY: wake phrase + command in one sentence executes command immediately
    allow, cmd, is_wake = detector.should_process_turn("Hey voice, what is 5 plus 5?")
    assert allow is True
    assert "what is 5 plus 5" in cmd
    assert is_wake is True


def test_synthesize_chime():
    chime = synthesize_chime(frequencies=(587.33, 880.0), duration_per_tone=0.05, sample_rate=16000)
    assert isinstance(chime, np.ndarray)
    assert chime.dtype == np.float32
    assert len(chime) == int(16000 * 0.10)
    assert np.max(np.abs(chime)) > 0.05


@pytest.mark.asyncio
async def test_orchestrator_turn_gating_with_wakeword():
    turn_manager = MagicMock()
    stt = MagicMock()
    llm = MagicMock()
    tts = MagicMock()
    wake_detector = WakeWordDetector(WakeWordConfig(enabled=True, wake_phrase="hey voice"))

    orch = StreamingVoiceOrchestrator(
        turn_manager=turn_manager,
        stt=stt,
        llm=llm,
        tts=tts,
        wake_detector=wake_detector,
    )

    # 1. Dormant turn with no wake word: STT returns text, but orchestrator gates it out
    stt.transcribe.return_value = "Random background conversation"
    fake_audio = np.zeros(1600, dtype=np.float32)

    await orch._handle_turn(fake_audio, turn_id=1)
    # LLM should NOT have been called
    llm.generate.assert_not_called()
    assert orch.tool_matcher.match_and_execute("Random background conversation") is None

    # 2. Wake phrase + command: STT returns "Hey voice, what time is it?"
    stt.transcribe.return_value = "Hey voice, what time is it?"
    llm.stream_generate.return_value = iter(["It", " is", " now", " noon."])
    tts.synthesize.return_value = np.zeros(800, dtype=np.float32)

    await orch._handle_turn(fake_audio, turn_id=2)
    # Turn was allowed and wake_detector is now awake
    assert wake_detector.is_awake() is True
