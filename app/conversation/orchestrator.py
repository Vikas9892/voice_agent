import asyncio
import time
import numpy as np

from app.audio.emotion import AcousticEmotionClassifier, default_emotion_classifier
from app.audio.playback import play_audio, stop_playback
from app.audio.preprocessing import preprocess_audio
from app.audio.wakeword import WakeWordDetector, default_wake_detector, synthesize_chime
from app.config import settings
from app.conversation.cancellation import CancellationCoordinator
from app.conversation.gate import PlaybackGate
from app.conversation.state import TurnState
from app.conversation.turn_manager import TurnManager
from app.intent.filler_policy import FillerPolicy
from app.intent.readiness import IntentReadinessDetector
from app.llm.filler_model import FillerModel
from app.llm.main_model import LocalLLM
from app.observability.events import TurnMetrics
from app.observability.metrics import MetricsLogger
from app.stt.local_stt import LocalSTT
from app.tools.builtin import FastToolMatcher
from app.tts.local_tts import LocalTTS
from app.tts.sentence_splitter import StreamingSentenceChunker


class StreamingVoiceOrchestrator:
    """Asynchronous orchestrator coordinating streaming VAD, speculative execution, and interruptible playback."""

    def __init__(
        self,
        turn_manager: TurnManager,
        stt: LocalSTT,
        llm: LocalLLM,
        tts: LocalTTS,
        cancellation: CancellationCoordinator | None = None,
        executor=None,
        metrics_logger: MetricsLogger | None = None,
        filler_model: FillerModel | None = None,
        filler_policy: FillerPolicy | None = None,
        readiness_detector: IntentReadinessDetector | None = None,
        sample_rate: int = 16000,
        frame_samples: int = 512,
        broadcaster=None,
        tool_matcher: FastToolMatcher | None = None,
        session_recorder=None,
        wake_detector: WakeWordDetector | None = None,
        emotion_classifier: AcousticEmotionClassifier | None = None,
    ):
        self.turn_manager = turn_manager
        self.stt = stt
        self.llm = llm
        self.tts = tts
        self.cancellation = cancellation or CancellationCoordinator()
        self.executor = executor
        self.metrics_logger = metrics_logger or MetricsLogger()
        self.filler_model = filler_model
        self.filler_policy = filler_policy or FillerPolicy()
        self.readiness_detector = readiness_detector or IntentReadinessDetector()
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        self.broadcaster = broadcaster
        self.tool_matcher = tool_matcher if tool_matcher is not None else FastToolMatcher()
        self.session_recorder = session_recorder
        self.wake_detector = wake_detector or default_wake_detector
        self.emotion_classifier = emotion_classifier or default_emotion_classifier
        self.audio_queue: asyncio.Queue = asyncio.Queue()
        self.active_turn_task: asyncio.Task | None = None
        self.active_metrics: TurnMetrics | None = None
        self.gate: PlaybackGate = PlaybackGate(self.filler_policy)
        self.speculative_task: asyncio.Task | None = None
        self.speculative_checked_frames: int = 0
        self._frame_count: int = 0

    def _emit(self, event_type: str, data: dict):
        if self.broadcaster:
            self.broadcaster.broadcast_threadsafe(event_type, data)

    async def _wait_playback(self, duration_sec: float, metrics: TurnMetrics) -> bool:
        """Wait for audio playback while watching for user barge-in. Returns False if interrupted."""
        elapsed = 0.0
        check_interval = 0.03
        while elapsed < duration_sec:
            if self.cancellation.is_cancelled():
                stop_playback()
                metrics.mark("playback_cancelled")
                self._emit("playback_cancelled", {"elapsed": elapsed})
                return False
            await asyncio.sleep(check_interval)
            elapsed += check_interval
        return True

    async def _check_and_trigger_speculation(self, audio_snapshot: np.ndarray, current_turn_id: int):
        """Asynchronously analyze partial STT and trigger speculative filler if intent is ready."""
        loop = asyncio.get_running_loop()
        try:
            partial = await loop.run_in_executor(self.executor, self.stt.transcribe, audio_snapshot)
        except Exception:
            return

        if self.cancellation.is_cancelled() or not partial.strip():
            return

        self._emit("partial_transcript", {"turn_id": current_turn_id, "text": partial})
        res = self.readiness_detector.evaluate(partial)
        if res.is_ready and self.filler_policy.is_eligible(partial) and self.speculative_task is None:
            if self.active_metrics:
                self.active_metrics.mark("speculative_filler_triggered")

            async def _spec_gen():
                cand = await loop.run_in_executor(self.executor, self.filler_model.generate_filler, partial)
                phrase = self.filler_policy.select_filler(partial, cand)
                audio = await loop.run_in_executor(self.executor, self.tts.synthesize, phrase, settings.tts_sample_rate)
                return phrase, audio

            self.speculative_task = asyncio.create_task(_spec_gen())

    async def _handle_turn(
        self,
        audio_buffer: np.ndarray,
        turn_id: int,
        speculative_task: asyncio.Task | None = None,
    ):
        """Asynchronous execution of dual-track STT -> (Filler || Main LLM) -> TTS -> Playback."""
        metrics = self.metrics_logger.create_turn_metrics(turn_id)
        self.active_metrics = metrics
        metrics.mark("user_turn_end_detected")
        self.gate.set_user_speaking(False)
        self.gate.main_ready = False
        self.gate.filler_played = False
        self.readiness_detector.reset()

        # 1. STT (run in bounded thread executor to keep event loop free)
        loop = asyncio.get_running_loop()
        transcript = await loop.run_in_executor(self.executor, self.stt.transcribe, audio_buffer)
        metrics.mark("stt_final_transcript")

        if self.cancellation.is_cancelled() or not transcript.strip():
            if speculative_task and not speculative_task.done():
                speculative_task.cancel()
            self.turn_manager.reset()
            return

        # Check wake word activation gating
        if self.wake_detector and self.wake_detector.config.enabled:
            allow_turn, cmd, is_new_wake = self.wake_detector.should_process_turn(transcript)
            if is_new_wake:
                self._emit("wakeword_triggered", {
                    "turn_id": turn_id,
                    "wake_phrase": self.wake_detector.config.wake_phrase,
                    "raw_transcript": transcript,
                    "command": cmd,
                })
                try:
                    chime = synthesize_chime(sample_rate=self.sample_rate)
                    import sounddevice as sd
                    sd.play(chime, samplerate=self.sample_rate)
                except Exception:
                    pass

            if not allow_turn:
                if speculative_task and not speculative_task.done():
                    speculative_task.cancel()
                self.turn_manager.reset()
                return

            transcript = cmd if cmd else transcript

        # Phase 18: Acoustic Emotion & Sentiment Classification
        active_emotion = None
        original_prosody = None
        if self.emotion_classifier and self.emotion_classifier.config.enabled:
            active_emotion = self.emotion_classifier.analyze(audio_buffer, transcript, sample_rate=self.sample_rate)
            self._emit("emotion_detected", {
                "turn_id": turn_id,
                "emotion": active_emotion.emotion.value,
                "confidence": active_emotion.confidence,
                "empathy_prompt": active_emotion.empathy_prompt,
                "prosody_delta": active_emotion.prosody_delta,
            })
            if active_emotion.empathy_prompt and self.emotion_classifier.config.adapt_prompt and hasattr(self.llm, "active_empathy_guidance"):
                self.llm.active_empathy_guidance = active_emotion.empathy_prompt

            if (
                active_emotion.prosody_delta
                and self.emotion_classifier.config.adapt_prosody
                and hasattr(self.tts, "prosody")
                and hasattr(self.tts.prosody, "speech_rate")
            ):
                orig_rate = self.tts.prosody.speech_rate
                orig_pitch = self.tts.prosody.pitch_factor
                delta_rate = active_emotion.prosody_delta.get("speech_rate", 1.0)
                delta_pitch = active_emotion.prosody_delta.get("pitch_factor", 1.0)
                self.tts.prosody.speech_rate = round(max(min(orig_rate * delta_rate, 2.0), 0.5), 2)
                self.tts.prosody.pitch_factor = round(max(min(orig_pitch * delta_pitch, 2.0), 0.5), 2)
                original_prosody = (orig_rate, orig_pitch)

        print(f"\n[User (Turn {turn_id})]: {transcript}")
        self._emit("final_transcript", {"turn_id": turn_id, "text": transcript})

        # Check for rapid tool intent match (e.g. time, math, system stats, notes)
        tool_match = self.tool_matcher.match_and_execute(transcript) if self.tool_matcher else None
        sentinel = object()
        sentence_queue = asyncio.Queue()

        if tool_match:
            tool_name, tool_raw, response = tool_match
            metrics.mark("tool_execution_completed")
            print(f"[Tool Executed ({tool_name})]: {tool_raw}")
            self._emit("tool_executed", {"turn_id": turn_id, "tool_name": tool_name, "result": tool_raw, "response": response})
            if speculative_task and not speculative_task.done():
                speculative_task.cancel()
            sentence_queue.put_nowait(response)
            sentence_queue.put_nowait(sentinel)
        else:
            # 2. Speculative / Dual-Track Filler Generation
            filler_task = speculative_task
            if filler_task is None and self.filler_policy.is_eligible(transcript) and self.filler_model is not None:
                metrics.mark("filler_generation_started")

                async def _generate_filler():
                    cand = await loop.run_in_executor(self.executor, self.filler_model.generate_filler, transcript)
                    phrase = self.filler_policy.select_filler(transcript, cand)
                    audio = await loop.run_in_executor(self.executor, self.tts.synthesize, phrase, settings.tts_sample_rate)
                    metrics.mark("filler_generation_completed")
                    return phrase, audio

                filler_task = asyncio.create_task(_generate_filler())

            # 3. Main LLM Generation with Sentence Boundary Streaming
            metrics.mark("main_llm_request_started")

            def _stream_llm():
                chunker = StreamingSentenceChunker()
                streamed = False
                if hasattr(self.llm, "stream_generate"):
                    try:
                        tokens = self.llm.stream_generate(transcript)
                        for token in tokens:
                            if not isinstance(token, str):
                                continue
                            streamed = True
                            if self.cancellation.is_cancelled():
                                break
                            for s in chunker.add_token(token):
                                loop.call_soon_threadsafe(sentence_queue.put_nowait, s)
                        for s in chunker.flush():
                            loop.call_soon_threadsafe(sentence_queue.put_nowait, s)
                    except Exception:
                        streamed = False

                if not streamed and hasattr(self.llm, "generate"):
                    try:
                        full_text = self.llm.generate(transcript)
                        if isinstance(full_text, str) and full_text.strip():
                            for s in chunker.add_token(full_text):
                                loop.call_soon_threadsafe(sentence_queue.put_nowait, s)
                            for s in chunker.flush():
                                loop.call_soon_threadsafe(sentence_queue.put_nowait, s)
                    except Exception:
                        pass

                loop.call_soon_threadsafe(sentence_queue.put_nowait, sentinel)

            loop.run_in_executor(self.executor, _stream_llm)

            # Check if speculative or background filler is ready to bridge latency gap
            if filler_task is not None and not self.gate.main_ready:
                try:
                    await asyncio.wait({filler_task}, timeout=0.08)
                    if filler_task.done() and not self.gate.main_ready:
                        f_phrase, f_audio = filler_task.result()
                        if self.gate.should_play_filler(f_phrase) and len(f_audio) > 0:
                            self.turn_manager.set_agent_speaking()
                            metrics.mark("agent_first_audio_played")
                            print(f"[Agent Filler]: {f_phrase}")
                            self._emit("agent_filler", {"turn_id": turn_id, "text": f_phrase})
                            play_audio(f_audio, sample_rate=settings.tts_sample_rate, blocking=False)
                            interrupted = not await self._wait_playback(len(f_audio) / settings.tts_sample_rate, metrics)
                            if interrupted:
                                self.metrics_logger.record_turn(metrics)
                                return
                except Exception:
                    pass

        # 4 & 5. Pipelined Sentence Synthesis and Playback
        metrics.mark("tts_request_started")
        played_sentences = []
        played_audio_chunks = []
        is_first_sentence = True
        interrupted = False

        while True:
            item = await sentence_queue.get()
            if item is sentinel or self.cancellation.is_cancelled():
                break

            sentence = item
            played_sentences.append(sentence)
            if is_first_sentence:
                metrics.mark("main_llm_first_token")

            # Synthesize sentence chunk
            chunk_audio = await loop.run_in_executor(
                self.executor, self.tts.synthesize, sentence, settings.tts_sample_rate
            )

            if is_first_sentence:
                metrics.mark("tts_first_audio_ready")
                self.gate.mark_main_ready()
                self.turn_manager.set_agent_speaking()
                self._emit("state_change", {"state": "AGENT_SPEAKING"})
                if "agent_first_audio_played" not in metrics.timestamps:
                    metrics.mark("agent_first_audio_played")
                metrics.mark("main_answer_first_audio_played")
                is_first_sentence = False

            if self.cancellation.is_cancelled():
                interrupted = True
                break

            if len(chunk_audio) > 0:
                played_audio_chunks.append(chunk_audio)
                print(f"[Agent Sentence]: {sentence}")
                self._emit("agent_sentence", {"turn_id": turn_id, "text": sentence})
                play_audio(chunk_audio, sample_rate=settings.tts_sample_rate, blocking=False)
                ok = await self._wait_playback(len(chunk_audio) / settings.tts_sample_rate, metrics)
                if not ok or self.cancellation.is_cancelled():
                    interrupted = True
                    break

        full_response = " ".join(played_sentences).strip()
        metrics.mark("main_llm_generation_completed")

        # Reset active empathy prompt and prosody
        if hasattr(self.llm, "active_empathy_guidance"):
            self.llm.active_empathy_guidance = None
        if original_prosody and hasattr(self.tts, "prosody"):
            self.tts.prosody.speech_rate, self.tts.prosody.pitch_factor = original_prosody

        if interrupted or self.cancellation.is_cancelled():
            summary = self.metrics_logger.record_turn(metrics)
            if active_emotion:
                summary["emotion"] = active_emotion.emotion.value
            self._emit("turn_interrupted", summary)
            self.turn_manager.reset()
            return

        if not full_response:
            self.turn_manager.reset()
            return

        print(f"[Agent (Turn {turn_id})]: {full_response}")
        self._emit("agent_response", {"turn_id": turn_id, "text": full_response})
        self.turn_manager.reset()
        self._emit("state_change", {"state": "IDLE"})
        summary = self.metrics_logger.record_turn(metrics)
        if active_emotion:
            summary["emotion"] = active_emotion.emotion.value
        self._emit("turn_completed", summary)
        if self.session_recorder:
            agent_audio_full = np.concatenate(played_audio_chunks) if played_audio_chunks else None
            loop.run_in_executor(
                self.executor,
                self.session_recorder.record_turn,
                turn_id,
                audio_buffer,
                agent_audio_full,
                self.sample_rate,
                settings.tts_sample_rate,
                transcript,
                full_response,
                summary,
            )
        print(f"[Turn {turn_id} complete. Perceived: {summary.get('perceived_latency_ms')}ms | Main: {summary.get('main_answer_latency_ms')}ms]")

    def _audio_callback(self, indata, frames, time_info, status):
        """SoundDevice InputStream callback pushing preprocessed 32ms frames to asyncio queue."""
        if status:
            pass
        frame = preprocess_audio(indata[:, 0].copy())
        self._frame_count += 1
        if self._frame_count % 4 == 0:
            rms = float(np.sqrt(np.mean(frame**2)))
            payload = {"rms": round(rms, 4)}
            np_ref = getattr(self.turn_manager, "noise_profiler", None)
            if np_ref:
                payload["noise_floor_rms"] = round(np_ref.noise_floor_rms, 5)
                payload["snr_db"] = round(np_ref.current_snr_db, 1)
                payload["adaptive_threshold"] = round(np_ref.compute_adaptive_threshold(settings.vad_threshold), 2)
            self._emit("audio_level", payload)
        self.audio_queue.put_nowait(frame)

    async def run_streaming(self, max_turns: int | None = None):
        """Run continuous live streaming audio loop with real-time barge-in and speculative execution."""
        import sounddevice as sd
        completed_turns = 0
        loop = asyncio.get_running_loop()

        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_samples,
            callback=lambda indata, frames, time_info, status: loop.call_soon_threadsafe(
                self._audio_callback, indata, frames, time_info, status
            ),
        )

        print("\n=== Live Streaming Voice Agent Active (Barge-In & Speculative Execution Enabled) ===")
        print("Start speaking into your microphone. Say anything, pause, or interrupt the agent.")

        with stream:
            while max_turns is None or completed_turns < max_turns:
                frame = await self.audio_queue.get()
                new_state, completed_audio = self.turn_manager.process_frame(frame)
                state_str = new_state.name if hasattr(new_state, "name") else str(new_state)
                if new_state == TurnState.IDLE and self.wake_detector and self.wake_detector.config.enabled and not self.wake_detector.is_awake():
                    state_str = "STANDBY"
                self._emit("state_change", {"state": state_str})

                if new_state == TurnState.INTERRUPTED:
                    # User interrupted agent during playback!
                    self.gate.set_user_speaking(True)
                    if self.active_metrics:
                        self.active_metrics.mark("interruption_detected")
                    self._emit("barge_in_detected", {"turn_id": self.cancellation.turn_id})
                    self.cancellation.cancel_current_turn()
                    if self.active_turn_task and not self.active_turn_task.done():
                        self.active_turn_task.cancel()
                    if self.speculative_task and not self.speculative_task.done():
                        self.speculative_task.cancel()
                    self.speculative_task = None
                    self.readiness_detector.reset()
                    self.turn_manager.state = TurnState.USER_SPEAKING

                elif new_state in (TurnState.USER_SPEAKING, TurnState.USER_PAUSED):
                    self.gate.set_user_speaking(True)
                    # Speculative trigger on partial speech (300-600ms before turn finalization)
                    n_frames = len(self.turn_manager.audio_chunks)
                    min_spec_frames = max(int(600 / self.turn_manager.frame_duration_ms), 4)
                    spec_interval_frames = max(int(350 / self.turn_manager.frame_duration_ms), 2)
                    if (
                        self.filler_model is not None
                        and self.speculative_task is None
                        and n_frames >= min_spec_frames
                        and (n_frames - self.speculative_checked_frames) >= spec_interval_frames
                    ):
                        self.speculative_checked_frames = n_frames
                        snapshot = np.concatenate(self.turn_manager.audio_chunks)
                        asyncio.create_task(self._check_and_trigger_speculation(snapshot, self.cancellation.turn_id))

                elif completed_audio is not None and len(completed_audio) > 0:
                    self.gate.set_user_speaking(False)
                    self.speculative_checked_frames = 0
                    turn_id = self.cancellation.start_new_turn()
                    completed_turns += 1
                    spec_task = self.speculative_task
                    self.speculative_task = None
                    self.active_turn_task = asyncio.create_task(
                        self._handle_turn(completed_audio, turn_id, speculative_task=spec_task)
                    )

