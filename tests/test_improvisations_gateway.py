from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from app.api.server import create_app
from app.audio.emotion import AcousticEmotionClassifier, EmotionConfig
from app.audio.session_recorder import SessionAudioRecorder
from app.conversation.cancellation import CancellationCoordinator
from app.conversation.state import TurnState
from app.llm.main_model import LocalLLM
from app.tts.local_tts import LocalTTS
from app.tts.prosody import ProsodyConfig


def test_ws_voice_applies_and_restores_emotion_adaptation(tmp_path):
    llm = LocalLLM()
    observed_prompts = []
    observed_rates = []

    def fake_stream(prompt):
        observed_prompts.append(llm._build_system_prompt(prompt))
        yield "I understand the issue."

    llm.stream_generate = fake_stream

    tts = LocalTTS(voice_model_path="nonexistent.onnx", prosody=ProsodyConfig(speech_rate=1.0, pitch_factor=1.0))
    orig_synth = tts.synthesize

    def tracking_synth(text, sample_rate=22050, prosody=None):
        observed_rates.append(tts.prosody.speech_rate)
        return orig_synth(text, sample_rate=sample_rate, prosody=prosody)

    tts.synthesize = tracking_synth

    sr = 16000
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    frustrated_audio = (0.4 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)

    orch = MagicMock()
    orch.executor = None
    orch.tool_matcher = None
    orch.session_recorder = SessionAudioRecorder(base_dir=str(tmp_path))
    orch.cancellation = CancellationCoordinator()
    orch.wake_detector = None
    orch.emotion_classifier = AcousticEmotionClassifier(EmotionConfig(enabled=True, adapt_prompt=True, adapt_prosody=True))
    orch.llm = llm
    orch.tts = tts
    orch.stt.transcribe.return_value = "This error is so annoying and wrong"
    orch.turn_manager.process_frame.return_value = (TurnState.USER_TURN_FINALIZING, frustrated_audio)

    app = create_app(orchestrator=orch)
    client = TestClient(app)

    with client.websocket_connect("/ws/voice") as ws:
        ws.receive_json()  # voice_session_ready
        ws.send_bytes(np.zeros(512, dtype=np.float32).tobytes())
        assert ws.receive_json()["type"] == "processing_turn"
        assert ws.receive_json()["type"] == "transcript"
        assert ws.receive_json()["type"] == "agent_response"
        assert len(ws.receive_bytes()) > 0
        assert ws.receive_json()["type"] == "playback_complete"

    # During WS turn: empathy guidance injected & speech_rate slowed for frustration (0.95)
    assert observed_prompts and "[Emotional Guidance:" in observed_prompts[0]
    assert observed_rates and observed_rates[0] == 0.95

    # After WS turn: restored cleanly
    assert llm.active_empathy_guidance is None
    assert tts.prosody.speech_rate == 1.0


def test_ws_voice_set_persona_syncs_prosody():
    tts = LocalTTS(voice_model_path="nonexistent.onnx", prosody=ProsodyConfig(speech_rate=1.0))
    orch = MagicMock()
    orch.tts = tts
    orch.llm = MagicMock()

    app = create_app(orchestrator=orch)
    client = TestClient(app)

    with client.websocket_connect("/ws/voice") as ws:
        ws.receive_json()  # voice_session_ready
        ws.send_json({"action": "set_persona", "name": "technologist"})
        msg = ws.receive_json()
        assert msg["type"] == "persona_updated"
        assert msg["persona"] == "technologist"
        assert msg["speech_rate"] == 1.15

    assert tts.prosody.speech_rate == 1.15


def test_static_js_uses_zero_gain_mic_sink():
    with open("app/static/app.js", "r", encoding="utf-8") as f:
        js = f.read()
    assert "createGain()" in js
    assert "silentGainNode.gain.value = 0" in js
