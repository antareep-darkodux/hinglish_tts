"""Flask routes for TTS API."""

import base64
import io
import json
import logging
import time

from flask import Response, jsonify, render_template, request, send_file

from ml import SPEAKERS, SAMPLE_RATE, generate_speech_complete, generate_speech_streaming_simple
from transliteration import transliterate_mixed_text
from hinglish_preprocessor import get_preprocessor

logger = logging.getLogger(__name__)


def register_routes(app):
    """Register all Flask routes."""
    
    @app.get("/")
    def index():
        return render_template("../frontend/templates/index.html", speakers=SPEAKERS)

    @app.get("/api/speakers")
    def get_speakers():
        return jsonify(
            [{"id": sid, "label": label} for sid, label in SPEAKERS.items()]
        )

    @app.post("/api/tts")
    def tts_endpoint():
        """Non-streaming endpoint that generates complete audio at once."""
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or "").strip()
        speaker = payload.get("speaker") or "kavya"

        if not text:
            return jsonify({"error": "Text is required."}), 400

        if speaker not in SPEAKERS:
            return jsonify({"error": f"Speaker '{speaker}' is not available."}), 400

        # Preprocess Hinglish text
        use_preprocessor = payload.get("preprocess", True)
        if use_preprocessor:
            preprocessor = get_preprocessor()
            text = preprocessor.preprocess(text, strategy="hybrid")
            logger.info(f"Preprocessed text: {text[:100]}...")

        transliterated_text = transliterate_mixed_text(text)

        try:
            # Generate complete audio
            audio = generate_speech_complete(transliterated_text, speaker)
                
        except Exception as exc:
            logger.exception("TTS generation failed")
            return jsonify({"error": str(exc)}), 500

        buffer = io.BytesIO()
        try:
            import soundfile as sf
        except ImportError as exc:
            return jsonify({"error": f"soundfile dependency missing: {exc}"}), 500

        sf.write(buffer, audio, SAMPLE_RATE, format="WAV")
        buffer.seek(0)
        response = send_file(
            buffer,
            mimetype="audio/wav",
            as_attachment=False,
            download_name="veena.wav",
        )
        encoded_text = base64.b64encode(transliterated_text.encode("utf-8")).decode("ascii")
        response.headers["X-Transliterated-Text"] = encoded_text
        return response

    @app.post("/api/tts/stream")
    def tts_stream_endpoint():
        """Streaming TTS endpoint - choose your streaming method here."""
        payload = request.get_json(silent=True) or {}
        text = (payload.get("text") or "").strip()
        speaker = payload.get("speaker") or "kavya"
        
        # Choose streaming method via parameter (default: simple)
        streaming_mode = payload.get("streaming_mode", "simple")  # Options: "simple", "token_by_token"

        if not text:
            return jsonify({"error": "Text is required."}), 400

        if speaker not in SPEAKERS:
            return jsonify({"error": f"Speaker '{speaker}' is not available."}), 400

        # Preprocess Hinglish text
        use_preprocessor = payload.get("preprocess", True)
        if use_preprocessor:
            preprocessor = get_preprocessor()
            text = preprocessor.preprocess(text, strategy="hybrid")
            logger.info(f"Preprocessed text: {text[:100]}...")

        transliterated_text = transliterate_mixed_text(text)

        def generate_audio_stream():
            """Generator that yields raw PCM audio chunks as JSON."""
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

                # Choose streaming method
                if streaming_mode == "token_by_token":
                    logger.info("Using token-by-token streaming (Svara-style)")
                    # Note: generate_speech_streaming_token_by_token is not implemented yet
                    # audio_generator = generate_speech_streaming_token_by_token(transliterated_text, speaker)
                    logger.warning("Token-by-token streaming not implemented, falling back to simple")
                    audio_generator = generate_speech_streaming_simple(transliterated_text, speaker)
                else:  # default: simple
                    logger.info("Using simple batched streaming (recommended)")
                    audio_generator = generate_speech_streaming_simple(transliterated_text, speaker)

                last_yield_time = time.time()
                logger.info("Starting streaming...", "time :", last_yield_time)
                for audio_chunk in audio_generator:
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

        response = Response(
            generate_audio_stream(),
            mimetype="application/x-ndjson",
            headers={
                "X-Transliterated-Text": base64.b64encode(transliterated_text.encode("utf-8")).decode("ascii"),
                "Transfer-Encoding": "chunked",
                "Cache-Control": "no-cache",
            },
        )
        return response

