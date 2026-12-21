import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


class UserEmotion(str, Enum):
    NEUTRAL = "neutral"
    EXCITED = "excited"
    FRUSTRATED = "frustrated"
    HESITANT = "hesitant"
    CALM = "calm"


@dataclass
class AcousticFeatures:
    """Acoustic feature vector extracted from speech audio buffer."""

    pitch_mean: float = 0.0          # Mean fundamental frequency F0 (Hz)
    pitch_std: float = 0.0           # Pitch variance / jitter (Hz)
    energy_rms: float = 0.0          # Average Root Mean Square energy
    energy_variance: float = 0.0     # Dynamic energy variance across frames
    zero_crossing_rate: float = 0.0  # Zero-crossing rate (articulation roughness)
    silence_ratio: float = 0.0       # Proportion of silence / hesitation pauses
    tempo_estimate: float = 0.0      # Energy-peak syllable rate estimate (Hz)

    def to_dict(self) -> Dict[str, float]:
        return {
            "pitch_mean": round(self.pitch_mean, 1),
            "pitch_std": round(self.pitch_std, 1),
            "energy_rms": round(self.energy_rms, 4),
            "energy_variance": round(self.energy_variance, 5),
            "zero_crossing_rate": round(self.zero_crossing_rate, 4),
            "silence_ratio": round(self.silence_ratio, 2),
            "tempo_estimate": round(self.tempo_estimate, 1),
        }


@dataclass
class EmotionResult:
    """Classification outcome fusing acoustic dynamics and lexical context."""

    emotion: UserEmotion
    confidence: float
    acoustic_features: Dict[str, float]
    empathy_prompt: str
    prosody_delta: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "emotion": self.emotion.value,
            "confidence": round(self.confidence, 2),
            "acoustic_features": self.acoustic_features,
            "empathy_prompt": self.empathy_prompt,
            "prosody_delta": self.prosody_delta,
        }


@dataclass
class EmotionConfig:
    """User preferences for real-time mood detection and response adaptation."""

    enabled: bool = True
    adapt_prompt: bool = True
    adapt_prosody: bool = True
    sensitivity: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "adapt_prompt": self.adapt_prompt,
            "adapt_prosody": self.adapt_prosody,
            "sensitivity": round(self.sensitivity, 2),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EmotionConfig":
        return cls(
            enabled=bool(data.get("enabled", True)),
            adapt_prompt=bool(data.get("adapt_prompt", True)),
            adapt_prosody=bool(data.get("adapt_prosody", True)),
            sensitivity=float(data.get("sensitivity", 0.5)),
        )


class AcousticEmotionClassifier:
    """Real-time CPU-optimized acoustic feature extractor and vocal mood classifier."""

    FRUSTRATION_KEYWORDS: Set[str] = {
        "wrong", "annoying", "ugh", "stupid", "error", "hate", "terrible", "bad",
        "broken", "stop", "fail", "useless", "ridiculous", "rubbish", "horrible",
    }
    EXCITEMENT_KEYWORDS: Set[str] = {
        "awesome", "great", "wow", "love", "amazing", "fantastic", "yay", "cool",
        "super", "wonderful", "excellent", "hurray", "happy", "brilliant", "perfect",
    }
    HESITATION_KEYWORDS: Set[str] = {
        "um", "uh", "err", "maybe", "perhaps", "confused", "guess", "dunno", "hmm",
    }
    CALM_KEYWORDS: Set[str] = {
        "thanks", "peace", "relax", "fine", "understood", "okay", "alright", "gentle",
    }

    EMPATHY_PROMPTS: Dict[UserEmotion, str] = {
        UserEmotion.FRUSTRATED: (
            "The user sounds frustrated or dissatisfied. Respond with calm empathy, "
            "acknowledge the difficulty directly, and provide immediate, concise solutions."
        ),
        UserEmotion.EXCITED: (
            "The user sounds energetic and enthusiastic. Respond with warmth, upbeat tone, "
            "and active engagement."
        ),
        UserEmotion.HESITANT: (
            "The user sounds uncertain or hesitant. Provide patient, supportive, and clear step-by-step guidance."
        ),
        UserEmotion.CALM: (
            "The user sounds calm and relaxed. Maintain a smooth, balanced conversational tone."
        ),
        UserEmotion.NEUTRAL: "",
    }

    PROSODY_DELTAS: Dict[UserEmotion, Dict[str, float]] = {
        UserEmotion.FRUSTRATED: {"speech_rate": 0.95, "pitch_factor": 0.95},
        UserEmotion.EXCITED: {"speech_rate": 1.10, "pitch_factor": 1.05},
        UserEmotion.HESITANT: {"speech_rate": 0.90, "pitch_factor": 1.00},
        UserEmotion.CALM: {"speech_rate": 0.98, "pitch_factor": 0.98},
        UserEmotion.NEUTRAL: {"speech_rate": 1.00, "pitch_factor": 1.00},
    }

    def __init__(self, config: Optional[EmotionConfig] = None):
        self.config = config or EmotionConfig()

    def update_config(self, **kwargs) -> EmotionConfig:
        for k, v in kwargs.items():
            if hasattr(self.config, k):
                val_type = type(getattr(self.config, k))
                setattr(self.config, k, val_type(v))
        return self.config

    def extract_features(self, audio: np.ndarray, sample_rate: int = 16000) -> AcousticFeatures:
        """Extract lightweight acoustic pitch, energy, and temporal features from 1D PCM audio."""
        if audio is None or len(audio) == 0:
            return AcousticFeatures()

        # Overall RMS
        overall_rms = float(np.sqrt(np.mean(audio**2)))

        # Frame-level RMS analysis (32ms frames = 512 samples @ 16kHz)
        frame_len = max(int(sample_rate * 0.032), 128)
        num_frames = len(audio) // frame_len
        if num_frames == 0:
            return AcousticFeatures(energy_rms=overall_rms)

        frames = audio[: num_frames * frame_len].reshape(num_frames, frame_len)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1))

        silence_threshold = 0.015
        silence_frames = np.sum(frame_rms < silence_threshold)
        silence_ratio = float(silence_frames / num_frames)
        energy_variance = float(np.var(frame_rms))

        # Zero-Crossing Rate
        zcr = float(np.mean(np.abs(np.diff(np.sign(audio)))) / 2.0)

        # Autocorrelation pitch (F0) estimation on voiced frames (RMS >= silence_threshold)
        min_lag = max(int(sample_rate / 400), 20)  # Max pitch: 400 Hz
        max_lag = min(int(sample_rate / 60), frame_len - 1)  # Min pitch: 60 Hz

        pitches: List[float] = []
        voiced_frames = frames[frame_rms >= silence_threshold]
        # shortcut: evaluate subset of voiced frames to bound CPU overhead under 1ms
        step = max(1, len(voiced_frames) // 16)
        for vf in voiced_frames[::step]:
            centered = vf - np.mean(vf)
            corr = np.correlate(centered, centered, mode="full")
            corr = corr[len(centered) - 1 :]
            if len(corr) > max_lag:
                search_region = corr[min_lag : max_lag + 1]
                if len(search_region) > 0:
                    peak_idx = int(np.argmax(search_region)) + min_lag
                    if corr[0] > 1e-6 and (corr[peak_idx] / corr[0]) > 0.25:
                        pitch_hz = sample_rate / peak_idx
                        pitches.append(pitch_hz)

        pitch_mean = float(np.mean(pitches)) if pitches else 120.0
        pitch_std = float(np.std(pitches)) if len(pitches) > 1 else 0.0

        # Temporal speech rate estimate: vectorized envelope peak rate
        envelope = np.abs(audio)
        thresh = overall_rms * 1.2
        if len(envelope) > 2:
            mid = envelope[1:-1]
            peaks = int(np.sum((mid > thresh) & (mid > envelope[:-2]) & (mid > envelope[2:])))
        else:
            peaks = 0
        duration_sec = max(len(audio) / sample_rate, 0.1)
        tempo = min(peaks / duration_sec, 15.0)

        return AcousticFeatures(
            pitch_mean=pitch_mean,
            pitch_std=pitch_std,
            energy_rms=overall_rms,
            energy_variance=energy_variance,
            zero_crossing_rate=zcr,
            silence_ratio=silence_ratio,
            tempo_estimate=tempo,
        )

    def analyze(
        self,
        audio: np.ndarray,
        transcript: str = "",
        sample_rate: int = 16000,
    ) -> EmotionResult:
        """Classify user vocal mood by fusing acoustic metrics and lexical context."""
        features = self.extract_features(audio, sample_rate=sample_rate)
        clean_words = set(re.findall(r"\b\w+\b", transcript.lower()))

        # Lexical score tallies
        lex_frustrated = len(clean_words & self.FRUSTRATION_KEYWORDS)
        lex_excited = len(clean_words & self.EXCITEMENT_KEYWORDS)
        lex_hesitant = len(clean_words & self.HESITATION_KEYWORDS)
        lex_calm = len(clean_words & self.CALM_KEYWORDS)

        # Score non-neutral candidate moods
        scores = {
            UserEmotion.EXCITED: 0.0,
            UserEmotion.FRUSTRATED: 0.0,
            UserEmotion.HESITANT: 0.0,
            UserEmotion.CALM: 0.0,
        }

        # Acoustic rule heuristics
        if features.pitch_mean > 175.0 and features.pitch_std > 25.0 and features.energy_rms > 0.04:
            scores[UserEmotion.EXCITED] += 0.45
        if features.energy_rms > 0.06 and (features.zero_crossing_rate > 0.14 or features.energy_variance > 0.003):
            scores[UserEmotion.FRUSTRATED] += 0.35
        if features.silence_ratio > 0.35 and features.energy_rms < 0.05:
            scores[UserEmotion.HESITANT] += 0.40
        if features.energy_rms < 0.035 and features.pitch_std < 15.0 and features.silence_ratio < 0.25:
            scores[UserEmotion.CALM] += 0.35

        # Lexical bonuses
        scores[UserEmotion.FRUSTRATED] += lex_frustrated * 0.45
        scores[UserEmotion.EXCITED] += lex_excited * 0.45
        scores[UserEmotion.HESITANT] += lex_hesitant * 0.35
        scores[UserEmotion.CALM] += lex_calm * 0.35

        # Rank winning emotion adjusted by configured sensitivity (default 0.5 -> 0.45 threshold)
        best_emotion, top_score = max(scores.items(), key=lambda x: x[1])
        confidence = min(max(top_score, 0.40), 0.99)
        threshold = max(0.25, min(0.70, 0.45 + (0.5 - self.config.sensitivity) * 0.4))

        if top_score < threshold:
            best_emotion = UserEmotion.NEUTRAL
            confidence = 0.50

        return EmotionResult(
            emotion=best_emotion,
            confidence=confidence,
            acoustic_features=features.to_dict(),
            empathy_prompt=self.EMPATHY_PROMPTS.get(best_emotion, ""),
            prosody_delta=self.PROSODY_DELTAS.get(best_emotion, {"speech_rate": 1.0, "pitch_factor": 1.0}),
        )

    def apply_adaptation(self, result: EmotionResult, llm: Any, tts: Any) -> Optional[Tuple[float, float]]:
        """Apply empathy prompt and temporary prosody modulation; returns saved (speech_rate, pitch_factor) or None."""
        if result.empathy_prompt and self.config.adapt_prompt and llm and hasattr(llm, "active_empathy_guidance"):
            llm.active_empathy_guidance = result.empathy_prompt

        if (
            result.prosody_delta
            and self.config.adapt_prosody
            and tts
            and hasattr(tts, "prosody")
            and isinstance(getattr(tts.prosody, "speech_rate", None), (int, float))
            and isinstance(getattr(tts.prosody, "pitch_factor", None), (int, float))
        ):
            orig_rate = tts.prosody.speech_rate
            orig_pitch = tts.prosody.pitch_factor
            tts.prosody.speech_rate = round(max(min(orig_rate * result.prosody_delta.get("speech_rate", 1.0), 2.0), 0.5), 2)
            tts.prosody.pitch_factor = round(max(min(orig_pitch * result.prosody_delta.get("pitch_factor", 1.0), 2.0), 0.5), 2)
            return (orig_rate, orig_pitch)
        return None

    @staticmethod
    def restore_adaptation(saved_prosody: Optional[Tuple[float, float]], llm: Any, tts: Any) -> None:
        """Restore base LLM empathy guidance and TTS prosody state after turn finishes or cancels."""
        if llm and hasattr(llm, "active_empathy_guidance"):
            llm.active_empathy_guidance = None
        if saved_prosody and tts and hasattr(tts, "prosody"):
            tts.prosody.speech_rate, tts.prosody.pitch_factor = saved_prosody


default_emotion_classifier = AcousticEmotionClassifier()
