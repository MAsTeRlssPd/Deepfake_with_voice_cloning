"""
FastAPI server — real-time face swap + voice cloning.

Endpoints
---------
GET  /                      Serve frontend
POST /api/upload-face       Upload target face (image bytes)
POST /api/upload-voice      Upload reference voice (audio file)
GET  /api/status            Health-check / readiness
WS   /ws/video              Bi-directional JPEG frame stream
WS   /ws/audio              Bi-directional PCM float32 audio stream
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
import uvicorn

from face_swap import FaceSwapper
from voice_clone import VoiceCloner

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(name)-18s  %(levelname)-7s  %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
face = FaceSwapper(width=320, height=240)
voice = VoiceCloner(device="cuda")


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading ML models (may take a minute on first run) …")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, voice.load_models)
    logger.info("✓ All models ready")
    yield
    voice.close()
    face.close()


app = FastAPI(title="DeepFace Live", lifespan=lifespan)

# ── static files ───────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index():
    return FileResponse("static/index.html")


# ── REST endpoints ──────────────────────────────────────────────────────────
@app.get("/api/status")
async def status():
    return JSONResponse({
        "face_ready": face.is_ready,
        "voice_ready": voice.reference_audio_path is not None,
        "models_loaded": voice._loaded,
        "device": voice.device,
        "sample_rate": voice.get_sample_rate(),
    })


@app.post("/api/upload-face")
async def upload_face(file: UploadFile = File(...)):
    data = await file.read()
    ok = face.set_target(data)
    if ok:
        return JSONResponse({"status": "ok", "message": "Face landmarks cached"})
    return JSONResponse(
        {"status": "error", "message": "No face detected in image — try a clearer photo"},
        status_code=400,
    )


@app.post("/api/upload-voice")
async def upload_voice(file: UploadFile = File(...)):
    data = await file.read()
    ok = voice.set_voice(data)
    if ok:
        return JSONResponse({
            "status": "ok",
            "message": "Reference voice cached",
            "sample_rate": voice.get_sample_rate(),
        })
    return JSONResponse(
        {"status": "error", "message": "Could not read audio file — try WAV or MP3"},
        status_code=400,
    )


from pydantic import BaseModel
from fastapi import Response

class TTSRequest(BaseModel):
    text: str

@app.post("/api/generate-tts")
async def generate_tts(req: TTSRequest):
    if not voice._loaded or not voice.reference_audio_path:
        return JSONResponse({"status": "error", "message": "Voice models not ready or no voice uploaded"}, status_code=400)
    
    loop = asyncio.get_event_loop()
    wav_bytes = await loop.run_in_executor(None, voice.generate_wav, req.text)
    
    if wav_bytes is None:
        return JSONResponse({"status": "error", "message": "TTS generation failed"}, status_code=500)
        
    return Response(content=wav_bytes, media_type="audio/wav")

# ── WebSocket: video (JPEG ↔ JPEG) ────────────────────────────────────────
@app.websocket("/ws/video")
async def ws_video(ws: WebSocket):
    await ws.accept()
    logger.info("Video WS connected")
    loop = asyncio.get_event_loop()
    try:
        while True:
            raw = await ws.receive_bytes()
            out = await loop.run_in_executor(None, face.swap, raw)
            await ws.send_bytes(out if out else raw)
    except WebSocketDisconnect:
        logger.info("Video WS disconnected")
    except Exception as exc:
        logger.exception("Video WS error: %s", exc)


# ── WebSocket: audio (PCM float32 ↔ PCM float32) ──────────────────────────
@app.websocket("/ws/audio")
async def ws_audio(ws: WebSocket):
    await ws.accept()
    logger.info("Audio WS connected")

    # Tell client the output sample-rate
    await ws.send_json({"type": "config", "sample_rate": voice.get_sample_rate()})

    loop = asyncio.get_event_loop()
    try:
        while True:
            raw = await ws.receive_bytes()
            duration_s = len(raw) / 4 / 16000
            logger.info("Audio WS: %.1fs chunk (%d bytes)", duration_s, len(raw))

            try:
                result = await loop.run_in_executor(None, voice.clone, raw)

                status = result.get("status", "error")

                if status == "ok":
                    audio_bytes = result["audio"]
                    logger.info("Audio WS: sending %d bytes of cloned audio", len(audio_bytes))
                    await ws.send_bytes(audio_bytes)

                elif status == "too_short":
                    await ws.send_json({
                        "type": "too_short",
                        "seconds": result.get("seconds", 0),
                    })

                elif status == "no_speech":
                    await ws.send_json({"type": "no_speech"})

                elif status == "not_ready":
                    await ws.send_json({"type": "not_ready"})

                else:  # error
                    msg = result.get("message", "unknown error")
                    logger.error("clone error: %s", msg)
                    await ws.send_json({"type": "error", "message": msg})

            except WebSocketDisconnect:
                return
            except Exception as e:
                logger.exception("Audio processing error: %s", e)
                try:
                    await ws.send_json({"type": "error", "message": str(e)})
                except Exception:
                    pass

    except WebSocketDisconnect:
        logger.info("Audio WS disconnected")
    except Exception as exc:
        logger.exception("Audio WS error: %s", exc)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
