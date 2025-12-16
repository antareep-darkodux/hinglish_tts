import base64
import io
import json
import logging
import os
import queue
import threading
import time
import numpy as np
import torch

from typing import Dict, Generator, List
from flask import Flask, Response, jsonify, render_template, request, send_file
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from transliteration import transliterate_mixed_text
from hinglish_preprocessor import get_preprocessor


os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

logger.setLevel(logging.INFO)

MODEL_ID = "maya-research/Veena"
#MODEL_ID = "hinglish_finetuned_tts"
SNAC_ID = "hubertsiuzdak/snac_24khz"
SAMPLE_RATE = 24_000
SPEAKERS: Dict[str, str] = {
    "kavya": "Kavya (Female)",
    "agastya": "Agastya (Male)",
    "maitri": "Maitri (Female)",
    "vinaya": "Vinaya (Male)",
}

START_OF_SPEECH_TOKEN = 128257
END_OF_SPEECH_TOKEN = 128258
START_OF_HUMAN_TOKEN = 128259
END_OF_HUMAN_TOKEN = 128260
START_OF_AI_TOKEN = 128261
END_OF_AI_TOKEN = 128262
AUDIO_CODE_BASE_OFFSET = 128266
TOKENS_PER_STEP = 7
CODEBOOK_SIZE = 4096
HIERARCHY_LEVELS = 3

app = Flask(__name__)


def _load_model():
    logger.info("Loading Veena model from %s", MODEL_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Check if MODEL_ID is a local path with PEFT adapter
    import os
    adapter_path = MODEL_ID if os.path.isdir(MODEL_ID) and os.path.exists(os.path.join(MODEL_ID, "adapter_config.json")) else None
    base_model_id = "maya-research/Veena"  # Base model for PEFT adapters
    
    # Optimize for stable GPU utilization with memory efficiency
    if torch.cuda.is_available():
        # Enable optimizations for better performance
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        logger.info(f"GPU: {gpu_name}")
        logger.info(f"GPU Memory: {gpu_memory:.2f} GB")
        
        # Clear any existing memory allocations
        torch.cuda.empty_cache()
        
        if adapter_path:
            # Load base model first, then apply PEFT adapter
            logger.info(f"Loading base model: {base_model_id}")
            model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
                max_memory={0: "20GB"},
                trust_remote_code=True,
            )
            logger.info(f"Loading PEFT adapter from: {adapter_path}")
            model = PeftModel.from_pretrained(model, adapter_path)
            # Merge adapter weights for faster inference (reduces overhead during generation)
            logger.info("Merging PEFT adapter weights for faster inference...")
            model = model.merge_and_unload()
            logger.info("✅ PEFT adapter merged successfully")
        else:
            # Load regular model
            logger.info("Loading model with memory-efficient settings...")
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16,
                device_map="auto",  # Let transformers handle device mapping automatically
                low_cpu_mem_usage=True,  # Use memory-efficient loading
                max_memory={0: "20GB"},  # Limit to 20GB to leave room for other processes
                trust_remote_code=True,
            )
        
        # Verify model is on GPU
        model_device = next(model.parameters()).device
        logger.info(f"✅ Model loaded on device: {model_device}")
        
        # Log actual GPU memory usage after loading
        torch.cuda.empty_cache()  # Clear any temporary allocations
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        logger.info(f"GPU Memory after model load: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
        logger.info(f"GPU Utilization: {allocated/gpu_memory*100:.1f}% of total GPU memory")
        
    else:
        # CPU fallback
        torch_dtype = torch.float32
        if adapter_path:
            logger.info(f"Loading base model: {base_model_id}")
            model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch_dtype,
                device_map=None,
                trust_remote_code=True,
            )
            logger.info(f"Loading PEFT adapter from: {adapter_path}")
            model = PeftModel.from_pretrained(model, adapter_path)
            # Merge adapter weights for faster inference (reduces overhead during generation)
            logger.info("Merging PEFT adapter weights for faster inference...")
            model = model.merge_and_unload()
            logger.info("✅ PEFT adapter merged successfully")
        else:
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype=torch_dtype,
                device_map=None,
                trust_remote_code=True,
            )

    if not torch.cuda.is_available():
        model = model.to(device)
    
    # Set to eval mode for inference
    model.eval()
    
    # Set reasonable memory fraction to leave room for inference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # Set memory fraction to 80% to leave room for KV cache and activations
        torch.cuda.memory.set_per_process_memory_fraction(0.80, device=0)
        logger.info("✅ Set GPU memory fraction to 80% for stable inference")
    
    # Load tokenizer from adapter path if it exists, otherwise from MODEL_ID
    tokenizer_path = adapter_path if adapter_path else MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    logger.info("Loading SNAC decoder from %s", SNAC_ID)
    snac_model = SNAC.from_pretrained(SNAC_ID).eval()
    if torch.cuda.is_available():
        snac_model = snac_model.cuda()

    return model, tokenizer, snac_model, device


model, tokenizer, snac_model, device = _load_model()
pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id


def _build_prompt_tokens(text: str, speaker: str) -> List[int]:
    prompt = f"<spk_{speaker}> {text}"
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)

    input_tokens = [
        START_OF_HUMAN_TOKEN,
        *prompt_tokens,
        END_OF_HUMAN_TOKEN,
        START_OF_AI_TOKEN,
        START_OF_SPEECH_TOKEN,
    ]

    return input_tokens


def _decode_snac_tokens(snac_tokens: List[int]) -> np.ndarray:
    """Decode a complete list of SNAC tokens to audio."""
    if not snac_tokens:
        raise ValueError("Model did not return any audio tokens.")

    usable_length = (len(snac_tokens) // TOKENS_PER_STEP) * TOKENS_PER_STEP
    if usable_length != len(snac_tokens):
        snac_tokens = snac_tokens[:usable_length]

    if not snac_tokens or len(snac_tokens) % TOKENS_PER_STEP != 0:
        raise ValueError("SNAC tokens shape is invalid.")

    llm_codebook_offsets = [
        AUDIO_CODE_BASE_OFFSET + i * CODEBOOK_SIZE for i in range(TOKENS_PER_STEP)
    ]
    codes_lvl = [[] for _ in range(HIERARCHY_LEVELS)]

    # Process in batches
    num_windows = len(snac_tokens) // TOKENS_PER_STEP
    for i in range(num_windows):
        start_idx = i * TOKENS_PER_STEP
        window = snac_tokens[start_idx : start_idx + TOKENS_PER_STEP]
        
        # Extract codes
        codes_lvl[0].append(window[0] - llm_codebook_offsets[0])
        codes_lvl[1].append(window[1] - llm_codebook_offsets[1])
        codes_lvl[1].append(window[4] - llm_codebook_offsets[4])
        codes_lvl[2].append(window[2] - llm_codebook_offsets[2])
        codes_lvl[2].append(window[3] - llm_codebook_offsets[3])
        codes_lvl[2].append(window[5] - llm_codebook_offsets[5])
        codes_lvl[2].append(window[6] - llm_codebook_offsets[6])
    
    # Check if we have valid codes
    if not all(codes_lvl) or len(codes_lvl[0]) == 0:
        raise ValueError(f"Failed to extract valid SNAC codes. Level lengths: {[len(c) for c in codes_lvl]}")

    snac_device = next(snac_model.parameters()).device
    hierarchical_codes = [
        torch.tensor(level_codes, dtype=torch.int32, device=snac_device).unsqueeze(0)
        for level_codes in codes_lvl
    ]

    # Validate bounds
    for idx, tensor in enumerate(hierarchical_codes):
        if torch.any((tensor < 0) | (tensor >= CODEBOOK_SIZE)):
            min_val = tensor.min().item()
            max_val = tensor.max().item()
            raise ValueError(
                f"Level {idx}: Invalid SNAC token values. "
                f"Range: [{min_val}, {max_val}], expected [0, {CODEBOOK_SIZE-1}]"
            )

    # Decode with SNAC
    snac_model.eval()
    with torch.no_grad():
        audio_hat = snac_model.decode(hierarchical_codes)

    # Convert to numpy
    audio = audio_hat.squeeze().clamp(-1.0, 1.0).cpu().numpy()
    
    # NaN/Inf check
    if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    
    return np.asarray(audio, dtype=np.float32)


# ============================================================================
# STREAMING METHOD 1: Simple Batched Streaming (RECOMMENDED - Most Reliable)
# ============================================================================
def generate_speech_streaming_simple(text: str, speaker: str) -> Generator[np.ndarray, None, None]:
    """Simplified streaming with small batches (7 tokens at a time).
    
    This is the most reliable approach - generates 7 tokens at a time (1 SNAC step)
    which gives low latency while being very stable.
    
    RECOMMENDED: Use this for production - it's reliable and fast.
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")
    
    start_time = time.time()
    logger.info(f"Starting simple batched streaming for speaker '{speaker}'")
    
    # Build input prompt
    input_tokens = _build_prompt_tokens(text, speaker)
    current_ids = torch.tensor([input_tokens], device=device, dtype=torch.long)
    
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE
    
    chunk_count = 0
    total_tokens = 0
    first_chunk_time = None
    
    # Generate in larger batches (70 tokens = ~10 chunks)
    # Same approach for both base and finetuned models
    BATCH_SIZE = 70
    snac_buffer: List[int] = []  # Buffer for SNAC tokens across batches
    
    with torch.inference_mode():
        eos_found = False
        max_iterations = 500  # Safety limit
        iteration = 0
        
        while not eos_found and total_tokens < 2000 and iteration < max_iterations:
            iteration += 1
            
            # Generate larger batch (multiple chunks at once)
            batch_start = time.time()
            output = model.generate(
                current_ids,
                max_new_tokens=BATCH_SIZE,
                do_sample=False,  # Greedy for speed
                use_cache=True,
                pad_token_id=pad_token_id,
                eos_token_id=END_OF_SPEECH_TOKEN,
            )
            batch_time = time.time() - batch_start
            
            # Extract new tokens
            new_tokens = output[0][current_ids.shape[1]:].tolist()
            
            if not new_tokens:
                logger.warning("No new tokens generated")
                break
            
            # Log tokens
            total_tokens += len(new_tokens)
            if iteration <= 3:  # Log first few iterations
                try:
                    decoded = tokenizer.decode(new_tokens, skip_special_tokens=False)
                    logger.info(f"Iteration {iteration}: {len(new_tokens)} tokens, decoded: {repr(decoded[:50])}")
                except Exception:
                    logger.info(f"Iteration {iteration}: {len(new_tokens)} tokens")
            
            # Check for EOS
            if END_OF_SPEECH_TOKEN in new_tokens or END_OF_AI_TOKEN in new_tokens:
                logger.info(f"EOS found after {total_tokens} tokens")
                # Remove tokens after EOS
                for i, tid in enumerate(new_tokens):
                    if tid in [END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN]:
                        new_tokens = new_tokens[:i]
                        eos_found = True
                        break
            
            # Extract SNAC tokens and add to buffer
            batch_snac_tokens = [t for t in new_tokens if token_min <= t < token_max]
            snac_buffer.extend(batch_snac_tokens)
            
            # Decode all complete chunks from buffer and yield them quickly
            # This minimizes delays between chunk arrivals for smoother playback
            chunks_to_yield = []
            while len(snac_buffer) >= TOKENS_PER_STEP:
                usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
                chunk_tokens = snac_buffer[:usable]
                snac_buffer = snac_buffer[usable:]
                
                try:
                    decode_start = time.time()
                    audio_chunk = _decode_snac_tokens(chunk_tokens)
                    decode_time = time.time() - decode_start
                    
                    chunk_count += 1
                    audio_duration = len(audio_chunk) / SAMPLE_RATE
                    
                    if first_chunk_time is None:
                        first_chunk_time = time.time() - start_time
                        logger.info(f"🎵 First chunk (TTFB): {first_chunk_time:.3f}s | {audio_duration:.3f}s audio")
                    
                    logger.info(
                        f"Chunk {chunk_count}: {audio_duration:.3f}s audio | "
                        f"Gen: {batch_time*1000:.1f}ms | Decode: {decode_time*1000:.1f}ms"
                    )
                    
                    # Collect chunks to yield them all at once (minimizes delays)
                    chunks_to_yield.append(audio_chunk)
                    
                except Exception as e:
                    logger.error(f"Decode failed: {e}")
            
            # Yield all decoded chunks in quick succession
            for audio_chunk in chunks_to_yield:
                yield audio_chunk
            
            # Update for next iteration
            current_ids = output
            
            if eos_found:
                break
        
        # Decode any remaining tokens in buffer
        if len(snac_buffer) >= TOKENS_PER_STEP:
            usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
            if usable > 0:
                try:
                    audio_chunk = _decode_snac_tokens(snac_buffer[:usable])
                    chunk_count += 1
                    audio_duration = len(audio_chunk) / SAMPLE_RATE
                    logger.info(f"Final chunk {chunk_count}: {audio_duration:.3f}s audio")
                    yield audio_chunk
                except Exception as e:
                    logger.error(f"Final decode error: {e}")
    
    total_time = time.time() - start_time
    logger.info(
        f"✅ Simple streaming complete: TTFB={first_chunk_time:.3f}s, "
        f"Total={total_time:.3f}s, {chunk_count} chunks, {total_tokens} tokens"
    )


# ============================================================================
# STREAMING METHOD 2: True Token-by-Token (Like Svara - More Complex)
# ============================================================================
def generate_speech_streaming_token_by_token(text: str, speaker: str) -> Generator[np.ndarray, None, None]:
    """TRUE token-by-token streaming exactly like Svara TTS.
    
    Generates one token at a time in a background thread for absolute minimum latency.
    This is more complex but gives the lowest possible TTFB.
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")
    
    start_time = time.time()
    logger.info(f"Starting token-by-token streaming for speaker '{speaker}'")
    
    # Build input prompt
    input_tokens = _build_prompt_tokens(text, speaker)
    input_ids = torch.tensor([input_tokens], device=device, dtype=torch.long)
    
    # Token queue for thread-safe communication
    token_queue = queue.Queue(maxsize=100)
    generation_complete = threading.Event()
    generation_error = [None]  # Use list to allow modification in thread
    
    def generation_worker():
        """Worker thread that generates tokens one by one."""
        try:
            with torch.inference_mode():
                # Initialize
                past_key_values = None
                current_input_ids = input_ids
                
                for step in range(2000):  # Max tokens
                    # Forward pass
                    outputs = model(
                        input_ids=current_input_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                        return_dict=True,
                    )
                    
                    # Get next token (greedy)
                    next_token_logits = outputs.logits[:, -1, :]
                    next_token_id = torch.argmax(next_token_logits, dim=-1).item()
                    
                    # Put token in queue
                    token_queue.put(next_token_id)
                    
                    # Check for EOS
                    if next_token_id in [END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN]:
                        logger.info(f"EOS token generated at step {step}")
                        break
                    
                    # Update for next iteration (KV cache maintained)
                    past_key_values = outputs.past_key_values
                    current_input_ids = torch.tensor([[next_token_id]], device=device, dtype=torch.long)
                    
        except Exception as e:
            logger.exception(f"Generation worker error: {e}")
            generation_error[0] = e
            token_queue.put(None)  # Signal error
        finally:
            generation_complete.set()
            logger.info("Generation worker finished")
    
    # Start generation thread
    generation_thread = threading.Thread(target=generation_worker, daemon=True)
    generation_thread.start()
    
    # Process tokens from queue
    snac_buffer: List[int] = []
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE
    
    chunk_count = 0
    total_tokens = 0
    first_chunk_time = None
    last_chunk_time = time.time()
    
    logger.info("Processing tokens as they arrive...")
    
    try:
        while True:
            try:
                # Get token from queue with timeout
                token_id = token_queue.get(timeout=1.0)
                
                if token_id is None:  # Error signal
                    if generation_error[0]:
                        raise generation_error[0]
                    break
                
                total_tokens += 1
                
                # Log token details
                is_snac = token_min <= token_id < token_max
                if total_tokens <= 20 or (total_tokens % 100 == 0 and not is_snac):
                    try:
                        token_str = tokenizer.convert_ids_to_tokens([token_id])[0]
                        logger.debug(f"Token {total_tokens}: ID={token_id}, is_snac={is_snac}, str={token_str}")
                    except Exception:
                        logger.debug(f"Token {total_tokens}: ID={token_id}, is_snac={is_snac}")
                
                # Check for EOS
                if token_id in [END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN]:
                    eos_type = "END_OF_SPEECH" if token_id == END_OF_SPEECH_TOKEN else "END_OF_AI"
                    logger.info(f"✅ {eos_type} received after {total_tokens} tokens")
                    break
                
                # Process SNAC tokens
                if is_snac:
                    snac_buffer.append(token_id)
                    
                    # Decode every 7 tokens (minimal latency)
                    if len(snac_buffer) >= TOKENS_PER_STEP:
                        usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
                        chunk_tokens = snac_buffer[:usable]
                        snac_buffer = snac_buffer[usable:]
                        
                        try:
                            decode_start = time.time()
                            audio_chunk = _decode_snac_tokens(chunk_tokens)
                            decode_time = time.time() - decode_start
                            
                            chunk_count += 1
                            audio_duration = len(audio_chunk) / SAMPLE_RATE
                            
                            current_time = time.time()
                            time_since_last = current_time - last_chunk_time
                            last_chunk_time = current_time
                            
                            if first_chunk_time is None:
                                first_chunk_time = current_time - start_time
                                logger.info(
                                    f"🎵 First chunk (TTFB): {first_chunk_time:.3f}s | "
                                    f"{len(chunk_tokens)} tokens -> {audio_duration:.3f}s audio"
                                )
                            else:
                                logger.info(
                                    f"Chunk {chunk_count}: {len(chunk_tokens)} tokens -> "
                                    f"{audio_duration:.3f}s audio | "
                                    f"Decode: {decode_time*1000:.1f}ms | Gap: {time_since_last*1000:.1f}ms"
                                )
                            
                            yield audio_chunk
                            
                        except Exception as e:
                            logger.error(f"Decode error: {e}")
                            snac_buffer = chunk_tokens + snac_buffer
                
            except queue.Empty:
                # Check if generation is complete
                if generation_complete.is_set():
                    logger.info("Generation complete, queue empty")
                    break
                continue
        
        # Wait for thread
        if generation_thread.is_alive():
            generation_thread.join(timeout=5.0)
        
        # Decode remaining tokens
        if len(snac_buffer) >= TOKENS_PER_STEP:
            usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
            if usable > 0:
                try:
                    audio_chunk = _decode_snac_tokens(snac_buffer[:usable])
                    chunk_count += 1
                    logger.info(f"Final chunk {chunk_count}: {len(audio_chunk)/SAMPLE_RATE:.3f}s audio")
                    yield audio_chunk
                except Exception as e:
                    logger.error(f"Final decode error: {e}")
        
        total_time = time.time() - start_time
        logger.info(
            f"✅ Token-by-token streaming complete: TTFB={first_chunk_time:.3f}s, "
            f"Total={total_time:.3f}s, {chunk_count} chunks, {total_tokens} tokens"
        )
        
    except Exception as e:
        logger.exception("Token processing failed")
        if generation_thread.is_alive():
            generation_thread.join(timeout=2.0)
        raise
    finally:
        if generation_thread.is_alive():
            generation_thread.join(timeout=1.0)


# ============================================================================
# NON-STREAMING METHOD: Generate Complete Audio (For Comparison)
# ============================================================================
def generate_speech_complete(text: str, speaker: str) -> np.ndarray:
    """Non-streaming generation - generates complete audio at once.
    
    Use this for the /api/tts endpoint (non-streaming).
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")
    
    start_time = time.time()
    logger.info(f"Starting complete generation for speaker '{speaker}'")
    
    # Build input prompt
    input_tokens = _build_prompt_tokens(text, speaker)
    input_ids = torch.tensor([input_tokens], device=device, dtype=torch.long)
    
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE
    
    with torch.inference_mode():
        # Generate all tokens at once
        output = model.generate(
            input_ids,
            max_new_tokens=2000,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_token_id,
            eos_token_id=END_OF_SPEECH_TOKEN,
        )
        
        # Extract tokens
        generated_tokens = output[0][input_ids.shape[1]:].tolist()
        
        # Extract SNAC tokens
        snac_tokens = [t for t in generated_tokens if token_min <= t < token_max]
        
        if not snac_tokens:
            raise ValueError("No SNAC tokens generated")
        
        # Decode all at once
        audio = _decode_snac_tokens(snac_tokens)
    
    total_time = time.time() - start_time
    audio_duration = len(audio) / SAMPLE_RATE
    logger.info(f"✅ Complete generation: {total_time:.3f}s for {audio_duration:.2f}s audio")
    
    return audio


# ============================================================================
# FLASK ROUTES
# ============================================================================

@app.get("/")
def index():
    return render_template("index.html", speakers=SPEAKERS)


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
                audio_generator = generate_speech_streaming_token_by_token(transliterated_text, speaker)
            else:  # default: simple
                logger.info("Using simple batched streaming (recommended)")
                audio_generator = generate_speech_streaming_simple(transliterated_text, speaker)

            last_yield_time = time.time()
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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8002, debug=True)