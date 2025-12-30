"""FastAPI routes for TTS API."""

import base64
import json
import logging
import time
from typing import Optional

from fastapi import APIRouter, Request, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from ml import SPEAKERS, SAMPLE_RATE, generate_speech_streaming_simple, generate_speech_streaming_async
from transliteration import transliterate_mixed_text
from hinglish_preprocessor import get_preprocessor

logger = logging.getLogger(__name__)

router = APIRouter()

# Templates will be set by the main app
templates: Optional[Jinja2Templates] = None


def set_templates(t: Jinja2Templates):
    """Set the templates instance from the main app."""
    global templates
    templates = t


class TTSRequest(BaseModel):
    text: str
    speaker: str = "kavya"
    streaming_mode: str = "simple"
    preprocess: bool = True


@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "speakers": SPEAKERS})


@router.get("/api/speakers")
async def get_speakers():
    return [{"id": sid, "label": label} for sid, label in SPEAKERS.items()]


@router.post("/api/tts/stream")
async def tts_stream_endpoint(payload: TTSRequest):
    """Streaming TTS endpoint - choose your streaming method here."""
    text = payload.text.strip()
    speaker = payload.speaker
    streaming_mode = payload.streaming_mode

    if not text:
        raise HTTPException(status_code=400, detail="Text is required.")

    if speaker not in SPEAKERS:
        raise HTTPException(status_code=400, detail=f"Speaker '{speaker}' is not available.")

    # Preprocess Hinglish text
    if payload.preprocess:
        preprocessor = get_preprocessor()
        text = preprocessor.preprocess(text, strategy="hybrid")
        logger.info(f"Preprocessed text: {text[:100]}...")

    transliterated_text = transliterate_mixed_text(text)

    async def generate_audio_stream_async():
        """Async generator that yields raw PCM audio chunks as JSON."""
        chunk_count = 0
        total_samples = 0
        start_time = time.time()

        try:
            # Send metadata first
            metadata = {
                "type": "metadata",
                "sample_rate": SAMPLE_RATE,
                "format": "float32",
                "channels": 1,
                "streaming_mode": streaming_mode
            }
            yield (json.dumps(metadata) + "\n").encode("utf-8")

            logger.info("Using async streaming (FastAPI native)")

            last_yield_time = time.time()
            logger.info(f"Starting async streaming... time: {last_yield_time}")
            
            async for audio_chunk in generate_speech_streaming_async(transliterated_text, speaker):
                chunk_count += 1
                total_samples += len(audio_chunk)
                
                current_yield_time = time.time()
                time_since_last_yield = current_yield_time - last_yield_time
                last_yield_time = current_yield_time

                # Convert float32 numpy array to bytes
                audio_bytes = audio_chunk.tobytes()
                
                # Send chunk as JSON
                chunk_info = {
                    "type": "audio",
                    "samples": len(audio_chunk),
                    "data": base64.b64encode(audio_bytes).decode("ascii")
                }
                chunk_json = json.dumps(chunk_info) + "\n"
                yield chunk_json.encode("utf-8")

                chunk_duration = len(audio_chunk) / SAMPLE_RATE
                logger.info(
                    f"📤 Sent chunk {chunk_count}: {len(audio_chunk)} samples "
                    f"({chunk_duration:.3f}s audio) | Gap: {time_since_last_yield*1000:.1f}ms"
                )

            total_time = time.time() - start_time
            total_duration = total_samples / SAMPLE_RATE
            logger.info(
                f"✅ Streaming completed: {chunk_count} chunks, {total_duration:.2f}s audio, "
                f"{total_time:.2f}s total time"
            )

        except Exception as exc:
            logger.exception("Streaming TTS generation failed")
            error_msg = json.dumps({"type": "error", "message": str(exc)}) + "\n"
            yield error_msg.encode("utf-8")
            raise

    headers = {
        "X-Transliterated-Text": base64.b64encode(transliterated_text.encode("utf-8")).decode("ascii"),
        "Cache-Control": "no-cache",
    }
    
    return StreamingResponse(
        generate_audio_stream_async(),
        media_type="application/x-ndjson",
        headers=headers,
    )
