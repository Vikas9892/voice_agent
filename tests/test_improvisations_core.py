import asyncio
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from app.audio.emotion import AcousticEmotionClassifier, EmotionConfig, UserEmotion
from app.conversation.orchestrator import StreamingVoiceOrchestrator
from app.llm.main_model import LocalLLM
from app.tts.local_tts import LocalTTS
from app.tts.prosody import ProsodyConfig


def test_emotion_sensitivity_scales_detection_threshold():
    sr = 16000
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    calm_audio = (0.03 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)

    # Low sensitivity raises threshold above acoustic baseline -> neutral
    low_sens = AcousticEmotionClassifier(EmotionConfig(sensitivity=0.1))
    res_low = low_sens.analyze(calm_audio, transcript="hello there", sample_rate=sr)
    assert res_low.emotion == UserEmotion.NEUTRAL

    # High sensitivity lowers threshold -> picks up subtle calm prosody
    high_sens = AcousticEmotionClassifier(EmotionConfig(sensitivity=0.95))
    res_high = high_sens.analyze(calm_audio, transcript="hello there", sample_rate=sr)
    assert res_high.emotion == UserEmotion.CALM


@pytest.mark.asyncio
async def test_orchestrator_restores_emotion_adaptation_on_cancel():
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

    sr = 16000
    t = np.linspace(0, 0.3, int(sr * 0.3), endpoint=False)
    audio = (0.4 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    stt.transcribe = MagicMock(return_value="This is broken and annoying!")

    async def cancelled_pipeline(**kwargs):
        # Confirm adaptation was active during execution
        assert llm.active_empathy_guidance is not None
        assert tts.prosody.speech_rate != 1.0
        raise asyncio.CancelledError()

    orch._execute_turn_pipeline = cancelled_pipeline

    with pytest.raises(asyncio.CancelledError):
        await orch._handle_turn(audio, turn_id=1)

    # Finally block must restore LLM guidance and base TTS prosody
    assert llm.active_empathy_guidance is None
    assert tts.prosody.speech_rate == 1.0
    assert tts.prosody.pitch_factor == 1.0
