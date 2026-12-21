from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.api.server import create_app
from app.audio.emotion import AcousticEmotionClassifier, EmotionConfig, UserEmotion


@pytest.fixture
def mock_orchestrator():
    orch = MagicMock()
    orch.tts = MagicMock()
    orch.stt = MagicMock()
    orch.llm = MagicMock()
    orch.emotion_classifier = AcousticEmotionClassifier(EmotionConfig(enabled=True, adapt_prompt=True, adapt_prosody=True))
    orch.turn_manager = MagicMock()
    orch.session_recorder = MagicMock()
    orch.session_recorder.base_dir = "test_sessions"
    orch.tool_matcher = None
    return orch


def test_get_emotion_config(mock_orchestrator):
    app = create_app(orchestrator=mock_orchestrator)
    client = TestClient(app)

    response = client.get("/api/emotion/config")
    assert response.status_code == 200
    data = response.json()
    assert "enabled" in data
    assert "adapt_prompt" in data
    assert "adapt_prosody" in data
    assert "sensitivity" in data
    assert "available_emotions" in data
    assert "frustrated" in data["available_emotions"]
    assert "excited" in data["available_emotions"]


def test_update_emotion_config(mock_orchestrator):
    app = create_app(orchestrator=mock_orchestrator)
    client = TestClient(app)

    payload = {"enabled": True, "adapt_prompt": False, "sensitivity": 0.8}
    response = client.post("/api/emotion/config", json=payload)
    assert response.status_code == 200
    res_data = response.json()
    assert res_data["status"] == "ok"
    assert res_data["config"]["adapt_prompt"] is False
    assert res_data["config"]["sensitivity"] == 0.8

    # Verify orchestrator emotion classifier updated
    assert mock_orchestrator.emotion_classifier.config.adapt_prompt is False
    assert mock_orchestrator.emotion_classifier.config.sensitivity == 0.8


def test_analyze_emotion_endpoint(mock_orchestrator):
    app = create_app(orchestrator=mock_orchestrator)
    client = TestClient(app)

    payload = {"text": "This annoying bug is completely wrong and broken"}
    response = client.post("/api/emotion/analyze", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["emotion"] == UserEmotion.FRUSTRATED.value
    assert "confidence" in data
    assert "empathy_prompt" in data
    assert "frustrated" in data["empathy_prompt"].lower()


def test_static_html_contains_emotion_controls():
    with open("app/static/index.html", "r", encoding="utf-8") as f:
        html = f.read()
    assert 'id="user-mood-pill"' in html
    assert 'id="empathy-prompt-toggle"' in html
    assert 'id="empathy-prosody-toggle"' in html
