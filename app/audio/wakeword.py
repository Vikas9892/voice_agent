import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class WakeWordConfig:
    """Configuration for streaming wake word detection and hands-free activation."""

    enabled: bool = False
    wake_phrase: str = "hey voice"
    sensitivity: float = 0.5
    timeout_seconds: float = 8.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "wake_phrase": self.wake_phrase,
            "sensitivity": round(self.sensitivity, 2),
            "timeout_seconds": round(self.timeout_seconds, 1),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WakeWordConfig":
        return cls(
            enabled=bool(data.get("enabled", False)),
            wake_phrase=str(data.get("wake_phrase", "hey voice")).strip().lower(),
            sensitivity=float(data.get("sensitivity", 0.5)),
            timeout_seconds=float(data.get("timeout_seconds", 8.0)),
        )


@dataclass
class WakeResult:
    """Evaluation result for wake phrase keyword matching."""

    detected: bool
    confidence: float
    matched_phrase: str
    command: str


def synthesize_chime(
    frequencies: Tuple[float, ...] = (587.33, 880.0),
    duration_per_tone: float = 0.09,
    sample_rate: int = 16000,
) -> np.ndarray:
    """Synthesize clean sine wave chime tones with smooth exponential decay."""
    samples_per_tone = int(sample_rate * duration_per_tone)
    t = np.linspace(0, duration_per_tone, samples_per_tone, endpoint=False)
    decay = np.exp(-5.0 * t)
    tones = []
    for freq in frequencies:
        tone = 0.25 * np.sin(2 * np.pi * freq * t) * decay
        tones.append(tone)
    return np.concatenate(tones).astype(np.float32)


class WakeWordDetector:
    """Streaming keyword matcher, state tracker, and auditory feedback coordinator."""

    AVAILABLE_WAKE_PHRASES: List[str] = [
        "hey voice",
        "computer",
        "jarvis",
        "assistant",
    ]

    def __init__(self, config: Optional[WakeWordConfig] = None):
        self.config = config or WakeWordConfig()
        self.last_wake_time: float = 0.0

    def is_awake(self) -> bool:
        """Returns True if hands-free mode is disabled or agent is within awake timeout window."""
        if not self.config.enabled:
            return True
        return (time.time() - self.last_wake_time) < self.config.timeout_seconds

    def trigger_wake(self) -> float:
        """Manually or phonetically transition agent to active awake state."""
        self.last_wake_time = time.time()
        return self.last_wake_time

    def sleep(self):
        """Immediately put agent into dormant standby state."""
        self.last_wake_time = 0.0

    def time_until_sleep(self) -> float:
        """Seconds remaining before returning to standby, or 0.0 if already dormant (-1.0 if hands-free disabled)."""
        if not self.config.enabled:
            return -1.0
        remaining = self.config.timeout_seconds - (time.time() - self.last_wake_time)
        return max(0.0, round(remaining, 1))

    def update_config(self, **kwargs) -> WakeWordConfig:
        for k, v in kwargs.items():
            if hasattr(self.config, k):
                val_type = type(getattr(self.config, k))
                setattr(self.config, k, val_type(v))
        if "wake_phrase" in kwargs:
            self.config.wake_phrase = str(kwargs["wake_phrase"]).strip().lower()
        return self.config

    def detect(self, text: str) -> WakeResult:
        """Evaluate input transcript against configured wake phrase."""
        if not text or not text.strip():
            return WakeResult(detected=False, confidence=0.0, matched_phrase="", command="")

        clean_text = re.sub(r"[^\w\s]", " ", text.lower())
        clean_target = re.sub(r"[^\w\s]", " ", self.config.wake_phrase.lower()).strip()
        clean_text_norm = " ".join(clean_text.split())

        # Exact substring or word boundary match
        pattern = re.compile(r"\b" + re.escape(clean_target) + r"\b", re.IGNORECASE)
        match = pattern.search(clean_text_norm)

        if match:
            # Extract remaining text outside the matched wake phrase
            start, end = match.start(), match.end()
            cmd_part = (clean_text_norm[:start] + " " + clean_text_norm[end:]).strip()
            # shortcut: simple whitespace clean, upgrade with alignment mapper if punctuation preservation is needed
            cleaned_cmd = re.sub(r"\s+", " ", cmd_part).strip(" ,.!?")
            return WakeResult(
                detected=True,
                confidence=1.0,
                matched_phrase=clean_target,
                command=cleaned_cmd,
            )

        # Fuzzy / phonetic fallback for single word phrases (e.g. "computer", "jarvis")
        target_tokens = clean_target.split()
        text_tokens = clean_text_norm.split()
        if len(target_tokens) == 1 and text_tokens:
            target_word = target_tokens[0]
            for idx, token in enumerate(text_tokens):
                score = self._token_similarity(token, target_word)
                min_thresh = max(0.70, 0.95 - (self.config.sensitivity * 0.3))
                if score >= min_thresh:
                    rem_tokens = text_tokens[:idx] + text_tokens[idx + 1 :]
                    cmd_part = " ".join(rem_tokens).strip(" ,.!?")
                    return WakeResult(
                        detected=True,
                        confidence=round(score, 2),
                        matched_phrase=token,
                        command=cmd_part,
                    )

        return WakeResult(detected=False, confidence=0.0, matched_phrase="", command=text.strip())

    def should_process_turn(self, transcript: str) -> Tuple[bool, str, bool]:
        """
        Determines whether a conversation turn should proceed based on wake state.
        Returns:
            (allow_turn, processed_command, is_new_wake_trigger)
        """
        if not self.config.enabled:
            return True, transcript, False

        currently_awake = self.is_awake()
        res = self.detect(transcript)

        if currently_awake:
            # Refresh sleep timer since conversation is actively proceeding
            self.trigger_wake()
            if res.detected:
                # User repeated wake phrase during active conversation
                cmd = res.command if res.command else ""
                return bool(cmd), cmd, False
            return True, transcript, False

        # In STANDBY: Require wake word
        if res.detected:
            self.trigger_wake()
            cmd = res.command if res.command else ""
            return bool(cmd), cmd, True

        return False, "", False

    @staticmethod
    def _token_similarity(a: str, b: str) -> float:
        """Fast character-level bigram Jaccard similarity score."""
        if a == b:
            return 1.0
        if not a or not b or abs(len(a) - len(b)) > 3:
            return 0.0
        bigrams_a = {a[i : i + 2] for i in range(len(a) - 1)}
        bigrams_b = {b[i : i + 2] for i in range(len(b) - 1)}
        if not bigrams_a or not bigrams_b:
            return 1.0 if a == b else 0.0
        intersection = len(bigrams_a & bigrams_b)
        union = len(bigrams_a | bigrams_b)
        return intersection / union if union > 0 else 0.0


default_wake_detector = WakeWordDetector()
