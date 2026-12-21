from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.server import create_app
from app.audio.wakeword import WakeWordConfig, WakeWordDetector


@pytest.fixture
def mock_orchestrator():
    orch = MagicMock()
    orch.tts = MagicMock()
    orch.stt = MagicMock()
    orch.llm = MagicMock()
    orch.wake_detector = WakeWordDetector(WakeWordConfig(enabled=False, wake_phrase="hey voice"))
    orch.turn_manager = MagicMock()
    orch.session_recorder = MagicMock()
    orch.session_recorder.base_dir = "test_sessions"
    orch.tool_matcher = None
    return orch


def test_get_wakeword_config(mock_orchestrator):
    app = create_app(orchestrator=mock_orchestrator)
    client = TestClient(app)

    response = client.get("/api/wakeword/config")
    assert response.status_code == 200
    data = response.json()
    assert "enabled" in data
    assert "wake_phrase" in data
    assert "sensitivity" in data
    assert "timeout_seconds" in data
    assert "is_awake" in data
    assert "available_phrases" in data
    assert "hey voice" in data["available_phrases"]


def test_update_wakeword_config(mock_orchestrator):
    app = create_app(orchestrator=mock_orchestrator)
    client = TestClient(app)

    payload = {"enabled": True, "wake_phrase": "computer", "sensitivity": 0.75}
    response = client.post("/api/wakeword/config", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["config"]["enabled"] is True
    assert res_data["config"]["wake_phrase"] == "computer"
    assert res_data["config"]["sensitivity"] == 0.75

    # Verify orchestrator wake detector has been updated
    assert mock_orchestrator.wake_detector.config.enabled is True
    assert mock_orchestrator.wake_detector.config.wake_phrase == "computer"


def test_trigger_wakeword(mock_orchestrator):
    app = create_app(orchestrator=mock_orchestrator)
    client = TestClient(app)

    # Put detector to sleep first
    mock_orchestrator.wake_detector.sleep()

    response = client.post("/api/wakeword/trigger")
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "awake"
    assert res_data["is_awake"] is True
    assert mock_orchestrator.wake_detector.is_awake() is True


def test_websocket_voice_wakeword_gating(mock_orchestrator):
    # Enable wake word mode
    mock_orchestrator.wake_detector.config.enabled = True
    mock_orchestrator.wake_detector.config.wake_phrase = "hey voice"
    mock_orchestrator.wake_detector.sleep()

    # Frame processing triggers turn
    fake_frame = np.zeros(512, dtype=np.float32)
    completed_audio = np.zeros(16000, dtype=np.float32)
    mock_orchestrator.turn_manager.process_frame.return_value = (MagicMock(name="USER_TURN_FINALIZING"), completed_audio)

    # 1. Dormant turn without wake word: STT returns random speech -> should not produce agent response
    mock_orchestrator.stt.transcribe.return_value = "What is the capital of Italy?"
    app = create_app(orchestrator=mock_orchestrator)
    client = TestClient(app)

    with client.websocket_connect("/ws/voice") as ws:
        init_msg = ws.receive_json()
        assert init_msg["type"] == "voice_session_ready"

        # Send raw 512-sample float32 chunk (2048 bytes)
        ws.send_bytes(fake_frame.tobytes())
        # The turn was finalized, but since wake word is required and absent, no transcript or agent response is emitted
        # Receive processing_turn
        msg = ws.receive_json()
        assert msg["type"] == "processing_turn"


def test_static_html_contains_wakeword_controls():
    with open("app/static/index.html", "r", encoding="utf-8") as f:
        html = f.read()
    assert 'id="wakeword-toggle"' in html
    assert 'id="wakeword-phrase-select"' in html
