from unittest.mock import MagicMock
import numpy as np
import pytest

from app.audio.emotion import (
    AcousticEmotionClassifier,
    AcousticFeatures,
    EmotionConfig,
    EmotionResult,
    UserEmotion,
)
from app.conversation.orchestrator import StreamingVoiceOrchestrator
from app.llm.main_model import LocalLLM
from app.tts.local_tts import LocalTTS
from app.tts.prosody import ProsodyConfig


def test_emotion_config_defaults_and_serialization():
    cfg = EmotionConfig()
    assert cfg.enabled is True
    assert cfg.adapt_prompt is True
    assert cfg.adapt_prosody is True
    assert cfg.sensitivity == 0.5

    d = cfg.to_dict()
    assert d["enabled"] is True
    assert d["adapt_prompt"] is True

    restored = EmotionConfig.from_dict({
        "enabled": False,
        "adapt_prompt": False,
        "adapt_prosody": True,
        "sensitivity": 0.8,
    })
    assert restored.enabled is False
    assert restored.adapt_prompt is False
    assert restored.adapt_prosody is True
    assert restored.sensitivity == 0.8


def test_acoustic_feature_extraction():
    classifier = AcousticEmotionClassifier()

    # Generate synthetic 16kHz speech-like audio (0.5 second sine wave with pauses)
    sr = 16000
    duration = 0.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # 200 Hz tone modulated
    audio = (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)

    features = classifier.extract_features(audio, sample_rate=sr)
    assert isinstance(features, AcousticFeatures)
    assert features.energy_rms > 0.05
    assert features.zero_crossing_rate > 0.01
    assert features.pitch_mean > 50.0

    # Empty audio handling
    empty_features = classifier.extract_features(np.zeros(0, dtype=np.float32))
    assert empty_features.energy_rms == 0.0


def test_emotion_classification_scenarios():
    classifier = AcousticEmotionClassifier()
    sr = 16000
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)

    # 1. Frustrated: loud audio + negative word
    loud_audio = (0.4 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    res_frustrated = classifier.analyze(loud_audio, transcript="This error is so annoying and wrong", sample_rate=sr)
    assert res_frustrated.emotion == UserEmotion.FRUSTRATED
    assert "frustrated" in res_frustrated.empathy_prompt.lower()
    assert res_frustrated.prosody_delta["speech_rate"] <= 1.0

    # 2. Excited: high pitch tone + excitement word
    high_pitch_audio = (0.3 * np.sin(2 * np.pi * 320 * t)).astype(np.float32)
    res_excited = classifier.analyze(high_pitch_audio, transcript="Wow this is awesome and amazing!", sample_rate=sr)
    assert res_excited.emotion == UserEmotion.EXCITED
    assert "energetic" in res_excited.empathy_prompt.lower()
    assert res_excited.prosody_delta["speech_rate"] >= 1.0

    # 3. Hesitant: lots of silence + filler word
    silent_audio = np.zeros(int(sr * 0.5), dtype=np.float32)
    silent_audio[100:300] = 0.02
    res_hesitant = classifier.analyze(silent_audio, transcript="Um uh maybe I guess", sample_rate=sr)
    assert res_hesitant.emotion == UserEmotion.HESITANT
    assert "uncertain" in res_hesitant.empathy_prompt.lower()

    # 4. Neutral baseline
    mid_audio = (0.05 * np.sin(2 * np.pi * 150 * t)).astype(np.float32)
    res_neutral = classifier.analyze(mid_audio, transcript="What time is the meeting?", sample_rate=sr)
    assert res_neutral.emotion in (UserEmotion.NEUTRAL, UserEmotion.CALM)


def test_llm_empathy_guidance_injection():
    llm = LocalLLM(system_prompt="You are a helpful assistant.")
    prompt_base = llm._build_system_prompt("Hello")
    assert prompt_base == "You are a helpful assistant."

    llm.active_empathy_guidance = "User is frustrated. Be concise."
    prompt_guided = llm._build_system_prompt("Hello")
    assert "[Emotional Guidance: User is frustrated. Be concise.]" in prompt_guided
    assert "You are a helpful assistant." in prompt_guided

    # Reset
    llm.active_empathy_guidance = None
    assert llm._build_system_prompt("Hello") == "You are a helpful assistant."


@pytest.mark.asyncio
async def test_orchestrator_emotion_adaptation():
    turn_manager = MagicMock()
    stt = MagicMock()
    llm = LocalLLM()
    prosody_cfg = ProsodyConfig(speech_rate=1.0, pitch_factor=1.0)
    tts = LocalTTS(prosody=prosody_cfg)

    classifier = AcousticEmotionClassifier(EmotionConfig(enabled=True, adapt_prompt=True, adapt_prosody=True))
    orch = StreamingVoiceOrchestrator(
        turn_manager=turn_manager,
        stt=stt,
        llm=llm,
        tts=tts,
        emotion_classifier=classifier,
    )

    events_emitted = []
    orch._emit = lambda event, data: events_emitted.append((event, data))

    sr = 16000
    t = np.linspace(0, 0.4, int(sr * 0.4), endpoint=False)
    audio = (0.4 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)

    stt.transcribe = MagicMock(return_value="This stupid bug is terrible!")
    llm.stream_generate = MagicMock(return_value=iter(["I", " will", " help", " fix", " this."]))

    await orch._handle_turn(audio, turn_id=1)

    # Verify emotion_detected was emitted
    emotion_events = [d for ev, d in events_emitted if ev == "emotion_detected"]
    assert len(emotion_events) == 1
    assert emotion_events[0]["emotion"] == "frustrated"

    # Verify active_empathy_guidance was cleared after turn
    assert llm.active_empathy_guidance is None

    # Verify base TTS prosody was restored
    assert tts.prosody.speech_rate == 1.0
    assert tts.prosody.pitch_factor == 1.0
