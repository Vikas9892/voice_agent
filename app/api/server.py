import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

import numpy as np

from app.audio.agc import AutoGainController
from app.audio.emotion import AcousticEmotionClassifier, default_emotion_classifier, EmotionConfig, UserEmotion
from app.audio.noise_profiler import AmbientNoiseProfiler
from app.audio.session_recorder import SessionAudioRecorder
from app.audio.wakeword import WakeWordConfig, WakeWordDetector, default_wake_detector, synthesize_chime
from app.config import settings
from app.knowledge.retriever import LocalKnowledgeBase
from app.llm.personas import default_persona_manager
from app.observability.metrics import MetricsLogger
from app.tts.prosody import ProsodyConfig, ProsodyManager, default_prosody_manager


class EventBroadcaster:
    """Manages active WebSocket connections and broadcasts real-time pipeline events."""

    def __init__(self):
        self.active_connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        async with self._lock:
            self.active_connections.add(websocket)

    async def disconnect(self, websocket: WebSocket):
        async with self._lock:
            self.active_connections.discard(websocket)

    async def broadcast(self, event_type: str, data: Dict[str, Any]):
        """Broadcast structured event payload to all connected clients."""
        if not self.active_connections:
            return
        payload = json.dumps({"type": event_type, "data": data, "timestamp": time.time()})
        stale = set()
        for ws in self.active_connections:
            try:
                await ws.send_text(payload)
            except Exception:
                stale.add(ws)
        if stale:
            async with self._lock:
                self.active_connections -= stale

    def broadcast_threadsafe(self, event_type: str, data: Dict[str, Any], loop: asyncio.AbstractEventLoop | None = None):
        """Helper to broadcast from non-async thread or callbacks."""
        try:
            target_loop = loop or asyncio.get_running_loop()
            target_loop.create_task(self.broadcast(event_type, data))
        except RuntimeError:
            pass


broadcaster = EventBroadcaster()


def create_app(orchestrator=None, metrics_logger: MetricsLogger | None = None) -> FastAPI:
    """Build and configure the FastAPI web application."""
    start_time = time.time()
    logger = metrics_logger or MetricsLogger()

    app = FastAPI(
        title="Local Voice Agent Dashboard",
        description="Local-first real-time speech telemetry and control interface",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # State references
    recorder = getattr(orchestrator, "session_recorder", None) if orchestrator else None
    if not recorder:
        recorder = SessionAudioRecorder()
    tm = getattr(orchestrator, "turn_manager", None) if orchestrator else None
    noise_profiler = getattr(tm, "noise_profiler", None) if tm else None
    if not noise_profiler:
        noise_profiler = AmbientNoiseProfiler()
    agc = getattr(tm, "agc", None) if tm else None
    if not agc:
        agc = AutoGainController()
    llm_ref = getattr(orchestrator, "llm", None) if orchestrator else None
    knowledge_base = getattr(llm_ref, "knowledge_base", None) if llm_ref else None
    if not knowledge_base:
        knowledge_base = LocalKnowledgeBase()
    prosody_manager = getattr(orchestrator, "prosody_manager", None) if orchestrator else None
    if not prosody_manager:
        prosody_manager = getattr(getattr(orchestrator, "tts", None), "prosody", None)
    if not prosody_manager or not isinstance(prosody_manager, ProsodyManager):
        prosody_manager = default_prosody_manager

    app.state.orchestrator = orchestrator
    app.state.metrics_logger = logger
    app.state.broadcaster = broadcaster
    app.state.session_recorder = recorder
    app.state.noise_profiler = noise_profiler
    app.state.agc = agc
    app.state.knowledge_base = knowledge_base
    app.state.rag_enabled = getattr(llm_ref, "rag_enabled", True) if llm_ref else True
    app.state.prosody_manager = prosody_manager
    wake_detector = getattr(orchestrator, "wake_detector", None) if orchestrator else None
    if not wake_detector or not isinstance(wake_detector, WakeWordDetector):
        wake_detector = WakeWordDetector()
    app.state.wake_detector = wake_detector
    emotion_classifier = getattr(orchestrator, "emotion_classifier", None) if orchestrator else None
    if not emotion_classifier or not isinstance(emotion_classifier, AcousticEmotionClassifier):
        emotion_classifier = AcousticEmotionClassifier()
    app.state.emotion_classifier = emotion_classifier

    @app.get("/health")
    async def health_check():
        return {
            "status": "healthy",
            "service": "local-voice-agent",
            "uptime_seconds": round(time.time() - start_time, 2),
            "streaming_active": orchestrator is not None,
            "connected_clients": len(broadcaster.active_connections),
        }

    @app.get("/api/config")
    async def get_config():
        return {
            "audio_sample_rate": settings.audio_sample_rate,
            "vad_threshold": settings.vad_threshold,
            "vad_min_silence_duration_ms": settings.vad_min_silence_duration_ms,
            "stt_model_size": settings.stt_model_size,
            "stt_compute_type": settings.stt_compute_type,
            "llm_model": settings.llm_model,
            "tts_voice_model": settings.tts_voice_model,
            "barge_in_enabled": settings.barge_in_enabled,
        }

    @app.post("/api/config")
    async def update_config(updates: Dict[str, Any]):
        for key, value in updates.items():
            if hasattr(settings, key):
                setattr(settings, key, value)
                if orchestrator and hasattr(orchestrator, "turn_manager") and key == "vad_threshold":
                    orchestrator.turn_manager.vad.threshold = float(value)
        await broadcaster.broadcast("config_updated", updates)
        return {"status": "updated", "config": updates}

    @app.get("/api/metrics")
    async def get_metrics():
        log = app.state.metrics_logger
        return {
            "turn_history": log.history[-20:],
            "aggregates": log.aggregate_kpis(),
        }

    @app.get("/api/personas")
    async def get_personas():
        return {
            "personas": default_persona_manager.list_personas(),
            "active": default_persona_manager.active_persona.name,
        }

    async def _apply_active_persona(persona) -> None:
        """Apply persona across LLM, prosody manager, TTS, and broadcast update."""
        if orchestrator and hasattr(orchestrator, "llm") and hasattr(orchestrator.llm, "set_persona"):
            orchestrator.llm.set_persona(persona)
        prosody_mgr = getattr(app.state, "prosody_manager", default_prosody_manager)
        prosody_mgr.set_rate(persona.speech_rate)
        if orchestrator and hasattr(orchestrator, "tts") and hasattr(orchestrator.tts, "prosody"):
            orchestrator.tts.prosody.speech_rate = persona.speech_rate
        await broadcaster.broadcast("persona_changed", {
            "name": persona.name,
            "display_name": persona.display_name,
            "speech_rate": persona.speech_rate,
            "voice_model": persona.voice_model,
        })

    @app.post("/api/personas/active")
    async def set_active_persona(payload: Dict[str, str]):
        name = payload.get("name", "")
        if default_persona_manager.set_active(name):
            persona = default_persona_manager.active_persona
            await _apply_active_persona(persona)
            return {"status": "ok", "active": persona.name, "speech_rate": persona.speech_rate}
        raise HTTPException(status_code=404, detail="Persona not found")

    @app.get("/api/tts/config")
    async def get_tts_config():
        prosody_mgr = getattr(app.state, "prosody_manager", default_prosody_manager)
        return prosody_mgr.config.to_dict()

    @app.post("/api/tts/config")
    async def update_tts_config(payload: Dict[str, Any]):
        prosody_mgr = getattr(app.state, "prosody_manager", default_prosody_manager)
        updated_cfg = prosody_mgr.update_config(**payload)
        if orchestrator and hasattr(orchestrator, "tts") and hasattr(orchestrator.tts, "prosody"):
            orchestrator.tts.prosody = updated_cfg
        await broadcaster.broadcast("tts_config_updated", updated_cfg.to_dict())
        return {"status": "ok", "config": updated_cfg.to_dict()}

    @app.get("/api/tts/voices")
    async def get_tts_voices():
        prosody_mgr = getattr(app.state, "prosody_manager", default_prosody_manager)
        return {
            "voices": prosody_mgr.list_voices(),
            "active_voice": prosody_mgr.config.voice_name,
        }

    @app.get("/api/wakeword/config")
    async def get_wakeword_config():
        w_det = getattr(app.state, "wake_detector", wake_detector)
        return {
            **w_det.config.to_dict(),
            "is_awake": w_det.is_awake(),
            "time_until_sleep": w_det.time_until_sleep(),
            "available_phrases": w_det.AVAILABLE_WAKE_PHRASES,
        }

    @app.post("/api/wakeword/config")
    async def update_wakeword_config(payload: Dict[str, Any]):
        w_det = getattr(app.state, "wake_detector", wake_detector)
        updated_cfg = w_det.update_config(**payload)
        if orchestrator and hasattr(orchestrator, "wake_detector"):
            orchestrator.wake_detector.config = updated_cfg
        res_data = {
            **updated_cfg.to_dict(),
            "is_awake": w_det.is_awake(),
            "time_until_sleep": w_det.time_until_sleep(),
        }
        await broadcaster.broadcast("wakeword_config_updated", res_data)
        return {"status": "ok", "config": res_data}

    @app.post("/api/wakeword/trigger")
    async def trigger_wakeword(payload: Dict[str, Any] = None):
        w_det = getattr(app.state, "wake_detector", wake_detector)
        wake_time = w_det.trigger_wake()
        event_payload = {
            "wake_phrase": w_det.config.wake_phrase,
            "wake_time": wake_time,
            "manual": True,
        }
        await broadcaster.broadcast("wakeword_triggered", event_payload)
        return {"status": "awake", "is_awake": True, "time_until_sleep": w_det.time_until_sleep()}

    @app.get("/api/emotion/config")
    async def get_emotion_config():
        emo = getattr(app.state, "emotion_classifier", emotion_classifier)
        return {
            **emo.config.to_dict(),
            "available_emotions": [e.value for e in UserEmotion],
        }

    @app.post("/api/emotion/config")
    async def update_emotion_config(payload: Dict[str, Any]):
        emo = getattr(app.state, "emotion_classifier", emotion_classifier)
        updated_cfg = emo.update_config(**payload)
        if orchestrator and hasattr(orchestrator, "emotion_classifier"):
            orchestrator.emotion_classifier.config = updated_cfg
        res_data = updated_cfg.to_dict()
        await broadcaster.broadcast("emotion_config_updated", res_data)
        return {"status": "ok", "config": res_data}

    @app.post("/api/emotion/analyze")
    async def analyze_emotion_post(payload: Dict[str, Any]):
        emo = getattr(app.state, "emotion_classifier", emotion_classifier)
        text = str(payload.get("text", "")).strip()
        dummy_audio = np.zeros(1600, dtype=np.float32)
        res = emo.analyze(dummy_audio, transcript=text)
        await broadcaster.broadcast("emotion_detected", {
            "emotion": res.emotion.value,
            "confidence": res.confidence,
            "empathy_prompt": res.empathy_prompt,
            "prosody_delta": res.prosody_delta,
        })
        return res.to_dict()

    @app.get("/api/sessions")
    async def get_sessions():
        rec = getattr(app.state, "session_recorder", recorder)
        return {"sessions": SessionAudioRecorder.list_all_sessions(base_dir=str(rec.base_dir))}

    @app.get("/api/sessions/{session_id}")
    async def get_session_detail(session_id: str):
        rec = getattr(app.state, "session_recorder", recorder)
        data = SessionAudioRecorder.load_session(session_id, base_dir=str(rec.base_dir))
        if not data:
            raise HTTPException(status_code=404, detail="Session not found")
        return data

    @app.get("/api/sessions/{session_id}/audio/{turn_id}/{speaker}")
    async def get_session_turn_audio(session_id: str, turn_id: int, speaker: str):
        rec = getattr(app.state, "session_recorder", recorder)
        if speaker not in ("user", "agent"):
            raise HTTPException(status_code=400, detail="Invalid speaker, must be 'user' or 'agent'")
        path = Path(rec.base_dir) / session_id / f"turn_{turn_id}_{speaker}.wav"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Audio file not found")
        return FileResponse(path, media_type="audio/wav")

    @app.post("/api/sessions/{session_id}/export")
    async def export_session_detail(session_id: str, payload: Dict[str, Any] = None):
        rec = getattr(app.state, "session_recorder", recorder)
        fmt = (payload or {}).get("format", "json")
        result = SessionAudioRecorder.export_session(session_id, fmt=fmt, base_dir=str(rec.base_dir))
        if result is None:
            raise HTTPException(status_code=404, detail="Session not found")
        if fmt.lower() in ("markdown", "md"):
            return PlainTextResponse(result, media_type="text/markdown")
        return JSONResponse(content=json.loads(result))

    @app.delete("/api/sessions/{session_id}")
    async def delete_session_detail(session_id: str):
        rec = getattr(app.state, "session_recorder", recorder)
        success = SessionAudioRecorder.delete_session(session_id, base_dir=str(rec.base_dir))
        if not success:
            raise HTTPException(status_code=404, detail="Session not found")
        return {"status": "deleted", "session_id": session_id}

    @app.get("/api/audio/noise-profile")
    async def get_noise_profile():
        np_ref = getattr(app.state, "noise_profiler", noise_profiler)
        agc_ref = getattr(app.state, "agc", agc)
        return {
            "noise_floor_rms": round(np_ref.noise_floor_rms, 6),
            "noise_floor_dbfs": round(np_ref.noise_floor_dbfs, 1),
            "current_snr_db": round(np_ref.current_snr_db, 1),
            "adaptive_threshold": round(np_ref.compute_adaptive_threshold(settings.vad_threshold), 2),
            "agc_enabled": agc_ref.enabled,
            "agc_gain": round(agc_ref.current_gain, 2),
        }

    @app.post("/api/audio/calibrate")
    async def calibrate_audio(payload: Dict[str, Any] = None):
        np_ref = getattr(app.state, "noise_profiler", noise_profiler)
        np_ref.start_calibration()
        # Collect test frames if audio queue has data
        if orchestrator and hasattr(orchestrator, "audio_queue"):
            try:
                collected = 0
                while collected < 10 and not orchestrator.audio_queue.empty():
                    frame = orchestrator.audio_queue.get_nowait()
                    np_ref.update(frame)
                    collected += 1
            except Exception:
                pass
        result = np_ref.finish_calibration()
        await broadcaster.broadcast("noise_calibrated", result)
        return {"status": "calibrated", "profile": result}

    @app.post("/api/audio/agc")
    async def update_agc_settings(payload: Dict[str, Any]):
        agc_ref = getattr(app.state, "agc", agc)
        if "enabled" in payload:
            agc_ref.enabled = bool(payload["enabled"])
        if "target_rms" in payload:
            agc_ref.target_rms = float(payload["target_rms"])
        await broadcaster.broadcast("agc_updated", {"enabled": agc_ref.enabled, "target_rms": agc_ref.target_rms})
        return {"status": "ok", "enabled": agc_ref.enabled, "target_rms": agc_ref.target_rms}

    @app.get("/api/knowledge")
    async def list_knowledge_documents():
        kb_ref = getattr(app.state, "knowledge_base", knowledge_base)
        return {
            "documents": kb_ref.list_documents(),
            "rag_enabled": getattr(app.state, "rag_enabled", True),
        }

    @app.post("/api/knowledge/documents")
    async def add_knowledge_document(payload: Dict[str, Any]):
        kb_ref = getattr(app.state, "knowledge_base", knowledge_base)
        title = str(payload.get("title", "")).strip()
        content = str(payload.get("content", "")).strip()
        doc_id = payload.get("doc_id")
        try:
            meta = kb_ref.add_document(title=title, content=content, doc_id=doc_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        await broadcaster.broadcast("knowledge_updated", {"action": "added", "document": meta})
        return {"status": "indexed", "document": meta}

    @app.post("/api/knowledge/query")
    async def query_knowledge_base(payload: Dict[str, Any]):
        kb_ref = getattr(app.state, "knowledge_base", knowledge_base)
        query = str(payload.get("query", "")).strip()
        top_k = int(payload.get("top_k", 3))
        if not query:
            raise HTTPException(status_code=400, detail="Query must be non-empty")
        results = kb_ref.search(query, top_k=top_k)
        return {"query": query, "results": results}

    @app.post("/api/knowledge/toggle")
    async def toggle_knowledge_rag(payload: Dict[str, Any]):
        enabled = bool(payload.get("enabled", True))
        app.state.rag_enabled = enabled
        if orchestrator and hasattr(orchestrator, "llm"):
            orchestrator.llm.rag_enabled = enabled
        await broadcaster.broadcast("rag_toggled", {"enabled": enabled})
        return {"status": "ok", "rag_enabled": enabled}

    @app.delete("/api/knowledge/documents/{doc_id}")
    async def delete_knowledge_document(doc_id: str):
        kb_ref = getattr(app.state, "knowledge_base", knowledge_base)
        if not kb_ref.remove_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found")
        await broadcaster.broadcast("knowledge_updated", {"action": "deleted", "doc_id": doc_id})
        return {"status": "deleted", "doc_id": doc_id}

    @app.websocket("/ws/events")
    async def websocket_events(websocket: WebSocket):
        await broadcaster.connect(websocket)
        # Send initial handshake state
        await websocket.send_text(
            json.dumps({
                "type": "connection_established",
                "data": {
                    "uptime_seconds": round(time.time() - start_time, 2),
                    "vad_threshold": settings.vad_threshold,
                    "barge_in_enabled": settings.barge_in_enabled,
                    "active_persona": default_persona_manager.active_persona.name,
                    "speech_rate": getattr(app.state, "prosody_manager", default_prosody_manager).config.speech_rate,
                    "wakeword_enabled": getattr(app.state, "wake_detector", wake_detector).config.enabled,
                    "wake_phrase": getattr(app.state, "wake_detector", wake_detector).config.wake_phrase,
                    "emotion_enabled": getattr(app.state, "emotion_classifier", emotion_classifier).config.enabled,
                },
                "timestamp": time.time(),
            })
        )
        try:
            while True:
                msg = await websocket.receive_text()
                try:
                    data = json.loads(msg)
                    if data.get("action") == "ping":
                        await websocket.send_text(json.dumps({"type": "pong", "timestamp": time.time()}))
                    elif data.get("action") == "toggle_barge_in":
                        settings.barge_in_enabled = not settings.barge_in_enabled
                        await broadcaster.broadcast("barge_in_toggled", {"enabled": settings.barge_in_enabled})
                except json.JSONDecodeError:
                    pass
        except WebSocketDisconnect:
            await broadcaster.disconnect(websocket)
        except Exception:
            await broadcaster.disconnect(websocket)

    @app.websocket("/ws/voice")
    async def websocket_voice(websocket: WebSocket):
        """Full-duplex audio stream for browser Web Audio microphone capture and playback."""
        await websocket.accept()
        audio_buffer = bytearray()
        chunk_size_bytes = settings.audio_chunk_samples * 4  # 512 samples * 4 bytes for float32
        turn_manager = getattr(orchestrator, "turn_manager", None) if orchestrator else None

        await websocket.send_text(
            json.dumps({
                "type": "voice_session_ready",
                "sample_rate": settings.audio_sample_rate,
                "persona": default_persona_manager.active_persona.name,
            })
        )

        try:
            while True:
                message = await websocket.receive()
                if "bytes" in message and message["bytes"]:
                    data = message["bytes"]
                    audio_buffer.extend(data)
                    while len(audio_buffer) >= chunk_size_bytes:
                        raw_chunk = bytes(audio_buffer[:chunk_size_bytes])
                        del audio_buffer[:chunk_size_bytes]
                        frame = np.frombuffer(raw_chunk, dtype=np.float32).copy()

                        if turn_manager:
                            new_state, completed_audio = turn_manager.process_frame(frame)
                            state_name = new_state.name if hasattr(new_state, "name") else str(new_state)
                            if state_name == "INTERRUPTED":
                                await websocket.send_text(json.dumps({"type": "barge_in"}))
                            elif completed_audio is not None and len(completed_audio) > 0:
                                await websocket.send_text(json.dumps({"type": "processing_turn"}))
                                loop = asyncio.get_running_loop()
                                transcript = ""
                                if orchestrator and hasattr(orchestrator, "stt"):
                                    transcript = await loop.run_in_executor(
                                        getattr(orchestrator, "executor", None),
                                        orchestrator.stt.transcribe,
                                        completed_audio,
                                    )

                                if transcript and transcript.strip():
                                    w_det = getattr(app.state, "wake_detector", wake_detector)
                                    if w_det.config.enabled:
                                        allow_turn, cmd, is_new_wake = w_det.should_process_turn(transcript)
                                        if is_new_wake:
                                            await broadcaster.broadcast("wakeword_triggered", {
                                                "wake_phrase": w_det.config.wake_phrase,
                                                "raw_transcript": transcript,
                                                "command": cmd,
                                            })
                                            # Send synthesized chime bytes to browser
                                            chime = synthesize_chime(sample_rate=settings.audio_sample_rate)
                                            await websocket.send_bytes(chime.tobytes())
                                        if not allow_turn:
                                            continue
                                        transcript = cmd if cmd else transcript

                                    await websocket.send_text(json.dumps({"type": "transcript", "text": transcript}))

                                    # Phase 18: Real-time Acoustic Emotion Detection & Adaptation
                                    emo_cls = getattr(app.state, "emotion_classifier", emotion_classifier)
                                    llm_ref_ws = getattr(orchestrator, "llm", None) if orchestrator else None
                                    tts_ref_ws = getattr(orchestrator, "tts", None) if orchestrator else None
                                    canc_ref = getattr(orchestrator, "cancellation", None) if orchestrator else None
                                    saved_prosody = None
                                    if emo_cls and emo_cls.config.enabled:
                                        emo_res = emo_cls.analyze(completed_audio, transcript, sample_rate=settings.audio_sample_rate)
                                        await broadcaster.broadcast("emotion_detected", {
                                            "emotion": emo_res.emotion.value,
                                            "confidence": emo_res.confidence,
                                            "empathy_prompt": emo_res.empathy_prompt,
                                            "prosody_delta": emo_res.prosody_delta,
                                        })
                                        saved_prosody = emo_cls.apply_adaptation(emo_res, llm_ref_ws, tts_ref_ws)

                                    try:
                                        if canc_ref and hasattr(canc_ref, "start_new_turn"):
                                            canc_ref.start_new_turn()
                                        tool_matcher = getattr(orchestrator, "tool_matcher", None)
                                        tool_match = tool_matcher.match_and_execute(transcript) if tool_matcher else None
                                        if tool_match:
                                            _, _, response = tool_match
                                            sentence_chunks = [response]
                                        else:
                                            from app.tts.sentence_splitter import StreamingSentenceChunker
                                            chunker = StreamingSentenceChunker()
                                            sentence_chunks = []
                                            if orchestrator and hasattr(orchestrator, "llm"):
                                                if hasattr(orchestrator.llm, "stream_generate"):
                                                    for token in orchestrator.llm.stream_generate(transcript):
                                                        if canc_ref and canc_ref.is_cancelled() is True:
                                                            break
                                                        for s in chunker.add_token(token):
                                                            sentence_chunks.append(s)
                                                    for s in chunker.flush():
                                                        sentence_chunks.append(s)
                                                else:
                                                    resp = orchestrator.llm.generate(transcript)
                                                    sentence_chunks = [resp]
                                            else:
                                                sentence_chunks = [f"Echo: {transcript}"]

                                        full_response = " ".join(sentence_chunks)
                                        await websocket.send_text(json.dumps({"type": "agent_response", "text": full_response}))

                                        if orchestrator and hasattr(orchestrator, "tts"):
                                            recorded_agent_chunks = []
                                            for idx, s in enumerate(sentence_chunks):
                                                if canc_ref and canc_ref.is_cancelled() is True:
                                                    break
                                                tts_chunk = await loop.run_in_executor(
                                                    getattr(orchestrator, "executor", None),
                                                    orchestrator.tts.synthesize,
                                                    s,
                                                    settings.tts_sample_rate,
                                                )
                                                if len(tts_chunk) > 0:
                                                    recorded_agent_chunks.append(tts_chunk)
                                                    await websocket.send_bytes(tts_chunk.tobytes())
                                            rec_ref = getattr(app.state, "session_recorder", recorder)
                                            if rec_ref:
                                                agent_audio = np.concatenate(recorded_agent_chunks) if recorded_agent_chunks else None
                                                turn_count = len(rec_ref._load_manifest().get("turns", [])) + 1
                                                await loop.run_in_executor(
                                                    getattr(orchestrator, "executor", None),
                                                    lambda: rec_ref.record_turn(
                                                        turn_id=turn_count,
                                                        user_audio=completed_audio,
                                                        agent_audio=agent_audio,
                                                        user_sample_rate=settings.audio_sample_rate,
                                                        agent_sample_rate=settings.tts_sample_rate,
                                                        user_text=transcript,
                                                        agent_text=full_response,
                                                        persona=default_persona_manager.active_persona.name,
                                                    ),
                                                )
                                            await websocket.send_text(
                                                json.dumps({
                                                    "type": "playback_complete",
                                                    "sample_rate": settings.tts_sample_rate,
                                                })
                                            )
                                    finally:
                                        if emo_cls:
                                            emo_cls.restore_adaptation(saved_prosody, llm_ref_ws, tts_ref_ws)
                elif "text" in message and message["text"]:
                    try:
                        req = json.loads(message["text"])
                        action = req.get("action")
                        if action == "ping":
                            await websocket.send_text(json.dumps({"type": "pong"}))
                        elif action == "interrupt":
                            if orchestrator and hasattr(orchestrator, "cancellation"):
                                orchestrator.cancellation.cancel_current_turn()
                            await websocket.send_text(json.dumps({"type": "barge_in"}))
                        elif action == "set_persona":
                            pname = req.get("name", "")
                            if default_persona_manager.set_active(pname):
                                persona = default_persona_manager.active_persona
                                await _apply_active_persona(persona)
                                await websocket.send_text(json.dumps({
                                    "type": "persona_updated",
                                    "persona": pname,
                                    "speech_rate": persona.speech_rate,
                                }))
                    except json.JSONDecodeError:
                        pass
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    # Static UI directory mounting if exists
    static_dir = os.path.join(os.path.dirname(__file__), "..", "static")
    if os.path.isdir(static_dir):
        app.mount("/static", StaticFiles(directory=static_dir), name="static")

        @app.get("/", response_class=HTMLResponse)
        async def serve_index():
            index_path = os.path.join(static_dir, "index.html")
            if os.path.exists(index_path):
                with open(index_path, "r", encoding="utf-8") as f:
                    return HTMLResponse(content=f.read())
            return HTMLResponse(content="<h1>Voice Agent API Active</h1><p>UI loading...</p>")

    return app
