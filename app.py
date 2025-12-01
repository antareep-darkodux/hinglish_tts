import base64
import io
import json
import logging
import os
import queue
import threading
import time
from typing import Dict, Generator, List

import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request, send_file
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, BitsAndBytesConfig

from transliteration import transliterate_mixed_text
from hinglish_preprocessor import get_preprocessor


os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

logger.setLevel(logging.INFO)

#MODEL_ID = "maya-research/Veena"
MODEL_ID = "./veena_hinglish_finetuned"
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
        
        logger.info("Loading model with memory-efficient settings...")
        
        # Use memory-efficient loading to prevent OOM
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
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)

    logger.info("Loading SNAC decoder from %s", SNAC_ID)
    snac_model = SNAC.from_pretrained(SNAC_ID).eval()
    if torch.cuda.is_available():
        snac_model = snac_model.cuda()
    
    # ULTRA-FAST OPTIMIZATION: torch.compile() for maximum speed (<2s target)
    # CUDAGraphs (used by torch.compile) doesn't work with dynamic tensor shapes in streaming,
    # but for complete generation at once, it's perfect and provides significant speedup
    if torch.cuda.is_available():
        # Warm up the model first to trigger compilation
        logger.info("Warming up model for compilation...")
        try:
            # Do a dummy forward pass to trigger compilation
            dummy_input = torch.tensor([[1, 2, 3]], device=device, dtype=torch.long)
            with torch.inference_mode():
                _ = model(dummy_input, use_cache=True)
            logger.info("✅ Model warmup complete")
        except Exception as e:
            logger.warning(f"Model warmup failed: {e}")
        
        try:
            logger.info("Compiling model with torch.compile() for <2s latency target...")
            # Use "max-autotune" for maximum speed (takes longer to compile but faster runtime)
            # This is worth it for non-streaming where we want absolute maximum speed
            # Note: First compilation will take 1-2 minutes for AUTOTUNE benchmarking
            model = torch.compile(model, mode="max-autotune", fullgraph=False)
            logger.info("✅ Model compiled with max-autotune - expect 30-40% speedup!")
            
            # Do another warmup after compilation
            logger.info("Warming up compiled model...")
            with torch.inference_mode():
                _ = model(dummy_input, use_cache=True)
            logger.info("✅ Compiled model warmup complete")
        except Exception as e:
            logger.warning(f"Could not compile model with max-autotune: {e}, trying reduce-overhead...")
            try:
                model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
                logger.info("✅ Model compiled with reduce-overhead")
            except Exception as e2:
                logger.warning(f"Could not compile model: {e2} (continuing without compilation)")
        
        # Also compile SNAC decoder for faster decoding
        try:
            logger.info("Compiling SNAC decoder with torch.compile()...")
            snac_model = torch.compile(snac_model, mode="max-autotune", fullgraph=False)
            logger.info("✅ SNAC decoder compiled with max-autotune!")
        except Exception as e:
            logger.warning(f"Could not compile SNAC decoder with max-autotune: {e}, trying reduce-overhead...")
            try:
                snac_model = torch.compile(snac_model, mode="reduce-overhead", fullgraph=False)
                logger.info("✅ SNAC decoder compiled with reduce-overhead")
            except Exception as e2:
                logger.warning(f"Could not compile SNAC decoder: {e2} (continuing without compilation)")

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


def _extract_snac_tokens(generated_ids: List[int]) -> List[int]:
    valid_tokens: List[int] = []
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE

    for token_id in generated_ids:
        if token_min <= token_id < token_max:
            valid_tokens.append(token_id)

    return valid_tokens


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

    # OPTIMIZED: Process in batches, skip validation in hot path (trust the model)
    num_windows = len(snac_tokens) // TOKENS_PER_STEP
    for i in range(num_windows):
        start_idx = i * TOKENS_PER_STEP
        window = snac_tokens[start_idx : start_idx + TOKENS_PER_STEP]
        
        # Fast extraction without validation (trust model output for speed)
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

    # OPTIMIZED: Fast validation (only check bounds, no detailed logging in hot path)
    for idx, tensor in enumerate(hierarchical_codes):
        if torch.any((tensor < 0) | (tensor >= CODEBOOK_SIZE)):
            min_val = tensor.min().item()
            max_val = tensor.max().item()
            raise ValueError(
                f"Level {idx}: Invalid SNAC token values. "
                f"Range: [{min_val}, {max_val}], expected [0, {CODEBOOK_SIZE-1}]"
            )

    # OPTIMIZED: Decode with SNAC - ensure model is in eval mode
    snac_model.eval()
    with torch.no_grad():
        audio_hat = snac_model.decode(hierarchical_codes)

    # OPTIMIZED: Fast conversion to numpy
    audio = audio_hat.squeeze().clamp(-1.0, 1.0).cpu().numpy()
    
    # Fast NaN/Inf check (only if needed)
    if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    
    return np.asarray(audio, dtype=np.float32)


def _decode_snac_tokens_batch(snac_tokens: List[int]) -> np.ndarray:
    """Decode a batch of SNAC tokens to audio. Same as _decode_snac_tokens but kept separate for clarity."""
    return _decode_snac_tokens(snac_tokens)


def _apply_fade(audio: np.ndarray, fade_samples: int = 240) -> np.ndarray:

    if len(audio) < fade_samples * 2:
        # If chunk is too short, just apply a short fade
        fade_samples = len(audio) // 4
    
    # Create fade-in curve (linear ramp from 0 to 1)
    fade_in = np.linspace(0.0, 1.0, fade_samples)
    
    # Create fade-out curve (linear ramp from 1 to 0)
    fade_out = np.linspace(1.0, 0.0, fade_samples)
    
    # Apply fades
    audio_faded = audio.copy()
    audio_faded[:fade_samples] *= fade_in
    audio_faded[-fade_samples:] *= fade_out
    
    return audio_faded




def _decode_snac_tokens_streaming(snac_tokens: List[int], use_sliding_window: bool = False) -> np.ndarray:
    """Decode SNAC tokens - simple decode without modifications.
    
    The sliding window approach was causing noise, so we use simple decoding.
    Frontend scheduling handles seamless playback.
    
    Args:
        snac_tokens: List of SNAC tokens to decode
        use_sliding_window: Ignored (disabled to prevent noise)
    
    Returns:
        Audio array (raw decoded audio)
    """
    # Just decode normally - no fades or sliding window
    # The frontend scheduling should handle seamless playback
    audio = _decode_snac_tokens_batch(snac_tokens)
    return audio


def generate_speech(text: str, speaker: str) -> Generator[np.ndarray, None, None]:
    """Generate speech in chunks of 70 tokens - pseudo-streaming for low latency.
    
    Generates 70 tokens at a time, decodes each chunk immediately, and yields audio.
    This gives fast first-chunk latency while still generating full audio.
    Uses crossfading between chunks for seamless playback.
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")
    
    start_time = time.time()
    
    # Build prompt tokens
    input_tokens = _build_prompt_tokens(text, speaker)
    current_ids = torch.tensor([input_tokens], device=device, dtype=torch.long)

    # No token limit - generate until EOS
    # We'll generate until the model naturally stops
    
    # Generate in chunks of 70 tokens for optimal streaming
    CHUNK_SIZE = 70
    generated_count = 0
    chunk_count = 0
    first_chunk_time = None
    
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE
    
    # Repetition detection (conservative - only for true infinite loops)
    recent_tokens = []  # Track recent tokens to detect loops
    REPETITION_WINDOW = 100  # Check last N tokens for repetition
    MAX_REPETITION_COUNT = 5  # Stop only if same pattern repeats 5+ times (very conservative)
    
    # ONE-CHUNK LOOKAHEAD BUFFER: Buffer audio chunks and yield only when next is ready
    # This ensures: chunk N is yielded only when chunk N+1 is generated
    audio_chunk_buffer = None  # Buffer to hold the previous chunk
    
    logger.info(f"Starting chunked generation: unlimited tokens in chunks of {CHUNK_SIZE} (no lookahead buffer for immediate streaming)")

    with torch.inference_mode():
        eos_found = False
        max_iterations = 1000  # Very high limit - only safety net, generation stops on EOS
        iteration_count = 0
        
        while not eos_found and iteration_count < max_iterations:
            iteration_count += 1
            # Generate fixed chunk size until EOS
            current_chunk_size = CHUNK_SIZE
            
            # Generate chunk
            chunk_start = time.time()
            chunk_start_absolute = chunk_start - start_time  # Time since generation started
            # Generate without eos_token_id to prevent early stopping
            # We'll check for EOS manually after generation
            output = model.generate(
                current_ids,
                max_new_tokens=current_chunk_size,
                do_sample=False,  # GREEDY = FASTEST
                pad_token_id=pad_token_id,
                repetition_penalty=1.05,  # Light repetition penalty to prevent loops without affecting quality
                # REMOVED eos_token_id - let it generate full chunk, we'll check EOS manually
                use_cache=True,  # CRITICAL: KV cache for speed
                num_beams=1,
                output_scores=False,
                return_dict_in_generate=False,
                renormalize_logits=False,
                output_attentions=False,
                output_hidden_states=False,
            )
            chunk_gen_time = time.time() - chunk_start
            chunk_gen_end_absolute = time.time() - start_time
            
            # Extract newly generated tokens
            input_len = current_ids.shape[1]
            new_tokens = output[0][input_len:].tolist()
            
            if not new_tokens:
                logger.warning(f"No new tokens generated in iteration {iteration_count}, stopping")
                break
            
            # Decode tokens to text for detailed logging
            try:
                decoded_text = tokenizer.decode(new_tokens, skip_special_tokens=False)
                # Also get individual token strings for detailed inspection
                token_strings = tokenizer.convert_ids_to_tokens(new_tokens, skip_special_tokens=False)
                logger.info(f"🔄 Iteration {iteration_count}: Generated {len(new_tokens)} tokens (total so far: {generated_count + len(new_tokens)})")
                logger.info(f"📝 Decoded text chunk: {repr(decoded_text)}")
                logger.info(f"🔤 Token breakdown: {token_strings[:20]}{'...' if len(token_strings) > 20 else ''}")
                logger.info(f"🔢 Token IDs: {new_tokens[:20]}{'...' if len(new_tokens) > 20 else ''}")
            except Exception as e:
                logger.warning(f"Failed to decode tokens: {e}")
                logger.info(f"🔄 Iteration {iteration_count}: Generated {len(new_tokens)} tokens (total so far: {generated_count + len(new_tokens)})")
            
            # Check for EOS - but only stop if we actually find a real EOS token
            eos_found = False
            if END_OF_SPEECH_TOKEN in new_tokens or END_OF_AI_TOKEN in new_tokens:
                eos_idx = len(new_tokens)
                eos_position = None
                for i, token in enumerate(new_tokens):
                    if token in [END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN]:
                        eos_idx = i
                        eos_position = i
                        eos_found = True
                        eos_type = "END_OF_SPEECH" if token == END_OF_SPEECH_TOKEN else "END_OF_AI"
                        logger.warning(f"⚠️ EOS token ({eos_type}) found at position {i} in chunk {iteration_count} (token {generated_count + i})")
                        logger.warning(f"⚠️ This will stop generation. If this is premature, check model behavior.")
                        break
                # Only use tokens up to (but not including) EOS
                new_tokens = new_tokens[:eos_idx]
                if not new_tokens:
                    logger.info("No tokens before EOS, stopping")
                    break
                else:
                    logger.info(f"Using {len(new_tokens)} tokens before EOS (discarded {len(new_tokens) - eos_idx} tokens after EOS)")
            else:
                # No EOS found - continue generating
                logger.info(f"✅ No EOS found in chunk {iteration_count}, continuing generation...")
            
            # Check for repetition loops (very conservative - only stop on true infinite loops)
            recent_tokens.extend(new_tokens)
            if len(recent_tokens) > REPETITION_WINDOW * 2:
                recent_tokens = recent_tokens[-REPETITION_WINDOW:]
            
            # Only check for repetition if we have enough tokens and it's a clear infinite loop
            # Very conservative: only stop on obvious infinite loops (same 2-3 tokens repeating 10+ times)
            if len(recent_tokens) >= 30 and iteration_count > 20:  # Only check after many iterations
                # Check for very short repeating patterns (2-3 tokens) that repeat MANY times
                # This catches true infinite loops, not legitimate audio patterns
                for pattern_size in [2, 3]:
                    if len(recent_tokens) >= pattern_size * 10:  # Need at least 10 repetitions
                        last_pattern = tuple(recent_tokens[-pattern_size:])
                        # Check if this exact short pattern repeats many times consecutively
                        pattern_count = 0
                        check_start = len(recent_tokens) - (pattern_size * 10)
                        for i in range(check_start, len(recent_tokens) - pattern_size + 1, pattern_size):
                            if tuple(recent_tokens[i:i+pattern_size]) == last_pattern:
                                pattern_count += 1
                            else:
                                break
                        
                        # Only stop if we see the EXACT same short pattern repeating 10+ times consecutively
                        # This is a true infinite loop, not normal audio generation
                        if pattern_count >= 10:
                            logger.error(f"⚠️ INFINITE LOOP detected! Pattern of {pattern_size} tokens repeated {pattern_count} times consecutively. Stopping generation.")
                            logger.error(f"   Pattern: {last_pattern}")
                            eos_found = True
                            break
                    
                    if eos_found:
                        break
            
            # Update state
            generated_count += len(new_tokens)
            current_ids = output  # Use full output for next iteration (maintains KV cache)
            
            # Extract SNAC tokens from this chunk
            snac_tokens = [token_id for token_id in new_tokens if token_min <= token_id < token_max]
            
            # Extract text tokens (non-SNAC tokens) for logging
            text_tokens = [token_id for token_id in new_tokens if not (token_min <= token_id < token_max)]
            if text_tokens:
                try:
                    text_chunk = tokenizer.decode(text_tokens, skip_special_tokens=False)
                    logger.info(f"📄 Text tokens in chunk {iteration_count}: {repr(text_chunk)}")
                except Exception as e:
                    logger.debug(f"Failed to decode text tokens: {e}")
            
            # Pad SNAC tokens to ensure they divide by 7 (complete SNAC groups)
            if len(snac_tokens) > 0:
                # Calculate how many tokens we need to pad to make it divisible by 7
                remainder = len(snac_tokens) % TOKENS_PER_STEP
                if remainder > 0:
                    # Pad with duplicate of last token to make it divisible by 7
                    padding_needed = TOKENS_PER_STEP - remainder
                    last_token = snac_tokens[-1] if snac_tokens else token_min
                    snac_tokens.extend([last_token] * padding_needed)
                    logger.debug(f"Padded {padding_needed} tokens to make {len(snac_tokens)} divisible by {TOKENS_PER_STEP}")
            
            # Decode audio chunk if we have valid SNAC tokens
            current_audio_chunk = None
            if len(snac_tokens) >= TOKENS_PER_STEP:
                # Now we're guaranteed to have complete SNAC groups (multiples of 7)
                usable = (len(snac_tokens) // TOKENS_PER_STEP) * TOKENS_PER_STEP
                chunk_snac_tokens = snac_tokens[:usable]
                
                try:
                    decode_start = time.time()
                    current_audio_chunk = _decode_snac_tokens(chunk_snac_tokens)
                    decode_time = time.time() - decode_start
                    
                    chunk_count += 1
                    audio_duration = len(current_audio_chunk) / SAMPLE_RATE
                    
                    # Get text context for this audio chunk (text tokens from the same generation batch)
                    chunk_text_context = ""
                    if text_tokens:
                        try:
                            chunk_text_context = tokenizer.decode(text_tokens, skip_special_tokens=False)
                        except Exception:
                            pass
                    
                    if first_chunk_time is None:
                        first_chunk_time = time.time() - start_time
                        logger.info(
                            f"🎵 First audio chunk decoded in {first_chunk_time:.3f}s | "
                            f"{len(chunk_snac_tokens)} tokens -> {audio_duration:.2f}s audio (buffered, waiting for next)"
                        )
                        if chunk_text_context:
                            logger.info(f"   📝 Associated text: {repr(chunk_text_context)}")
                    else:
                        # Calculate time since last chunk was decoded
                        time_since_start = time.time() - start_time
                        logger.info(
                            f"Chunk {chunk_count}: {len(chunk_snac_tokens)} tokens -> "
                            f"{audio_duration:.2f}s audio | "
                            f"Gen: {chunk_gen_time*1000:.1f}ms | Decode: {decode_time*1000:.1f}ms | "
                            f"Total time: {time_since_start:.3f}s | "
                            f"Gen started at: {chunk_start_absolute:.3f}s | "
                            f"Gen ended at: {chunk_gen_end_absolute:.3f}s"
                        )
                        if chunk_text_context:
                            logger.info(f"   📝 Associated text: {repr(chunk_text_context)}")
                except Exception as e:
                    logger.error(f"Failed to decode chunk: {e}")
            
            # IMMEDIATE YIELD: No buffering, yield audio chunks immediately for seamless playback
            if current_audio_chunk is not None:
                yield_time = time.time() - start_time
                yield current_audio_chunk
                logger.info(
                    f"📤 Yielded chunk {chunk_count} immediately at {yield_time:.3f}s "
                    f"(no buffering for seamless streaming)"
                )
            
            # If EOS was found, break immediately
            if eos_found:
                logger.info(f"✅ EOS found, stopping generation after {iteration_count} iterations, {generated_count} total tokens")
                logger.info(f"📊 Final stats: {chunk_count} audio chunks generated")
                break
                
            # No token limit - generate until EOS token is found naturally
            # Continue to next iteration if no EOS found
            logger.debug(f"Continuing generation - iteration {iteration_count}, {generated_count} tokens so far")
    
    
    total_time = time.time() - start_time
    
    # Log completion reason
    if iteration_count >= max_iterations:
        logger.warning(f"⚠️ Generation stopped due to iteration limit ({max_iterations})")
    elif eos_found:
        logger.info(f"✅ Generation completed naturally with EOS token")
    else:
        logger.info(f"✅ Generation completed after {generated_count} tokens")
    
    if first_chunk_time:
        logger.info(
            f"✅ Chunked generation complete: {chunk_count} chunks, "
            f"TTFB: {first_chunk_time:.3f}s, Total: {total_time:.3f}s (immediate streaming)"
        )


def _validate_snac_token_window(window: List[int]) -> bool:
    """Validate that a 7-token window contains valid SNAC tokens in correct codebook ranges."""
    if len(window) != TOKENS_PER_STEP:
        return False
    
    llm_codebook_offsets = [
        AUDIO_CODE_BASE_OFFSET + i * CODEBOOK_SIZE for i in range(TOKENS_PER_STEP)
    ]
    
    for i, token_id in enumerate(window):
        codebook_min = llm_codebook_offsets[i]
        codebook_max = codebook_min + CODEBOOK_SIZE
        if not (codebook_min <= token_id < codebook_max):
            logger.debug(
                f"Token {i} in window invalid: {token_id} not in range "
                f"[{codebook_min}, {codebook_max})"
            )
            return False
    
    return True


def _find_valid_snac_sequence(tokens: List[int], start_idx: int = 0) -> tuple[int, List[int]] | None:
    """Find a valid sequence of 7 SNAC tokens starting from start_idx.
    
    Returns (next_start_idx, valid_window) if found, None otherwise.
    """
    llm_codebook_offsets = [
        AUDIO_CODE_BASE_OFFSET + i * CODEBOOK_SIZE for i in range(TOKENS_PER_STEP)
    ]
    
    # Try to find a valid sequence starting from start_idx
    for i in range(start_idx, len(tokens) - TOKENS_PER_STEP + 1):
        window = tokens[i:i + TOKENS_PER_STEP]
        if _validate_snac_token_window(window):
            return (i + TOKENS_PER_STEP, window)
    
    return None


def generate_speech_streaming(text: str, speaker: str) -> Generator[np.ndarray, None, None]:
    """Streaming generation with token-by-token processing and seamless audio chunks."""
    
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")


    start_time = time.time()
    logger.info(f"Starting TRUE streaming speech generation for speaker '{speaker}', text length: {len(text)} chars")

    input_tokens = _build_prompt_tokens(text, speaker)
    input_ids = torch.tensor([input_tokens], device=device)

    # No token limit - generate until EOS for complete speech
    logger.info(f"Starting unlimited token streaming generation until EOS")

    # Buffer for SNAC tokens - we decode as soon as we have complete groups
    snac_token_buffer: List[int] = []
    # Buffer for text tokens to associate with audio chunks
    text_token_buffer: List[int] = []
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE
    
    generation_start = time.time()
    first_chunk_time = None
    total_decoded = 0
    chunk_count = 0
    total_tokens = 0
    
    # Monitor GPU utilization
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        initial_memory = torch.cuda.memory_allocated() / 1e9
        logger.info(f"Initial GPU memory: {initial_memory:.2f} GB")
    
    # CRITICAL FIX: Use batched generation for faster throughput
    # Generate tokens in batches to achieve generation rate > playback rate
    # This prevents gaps by ensuring chunks arrive faster than they play
    current_ids = input_ids.clone()
    generated_count = 0
    min_chunk_size = TOKENS_PER_STEP  # Decode every 7 tokens (1 SNAC step)
    BATCH_SIZE = 14  # Generate 14 tokens at once (2 SNAC steps) for better throughput
    
    # Track recent tokens for repetition penalty
    recent_tokens: List[int] = []
    REPETITION_PENALTY = 1.05
    TEMPERATURE = 0.4
    TOP_P = 0.9
    
    with torch.no_grad():
        eos_found = False
        last_chunk_time = time.time()
        
        # Token generation timing stats
        token_times = []
        total_forward_time = 0.0
        total_sampling_time = 0.0
        
        max_iterations = 1000  # Very high limit - only safety net, generation stops on EOS
        iteration_count = 0
        
        while not eos_found and iteration_count < max_iterations:
            iteration_count += 1
            # Generate a batch of tokens for better GPU utilization and throughput
            batch_start = time.time()
            current_batch_size = BATCH_SIZE
            
            # Use model.generate() for efficient batched generation
            # This is MUCH faster than one token at a time
            # Generate without eos_token_id to prevent early stopping
            # We'll check for EOS manually after generation
            batch_output = model.generate(
                current_ids,
                max_new_tokens=current_batch_size,
                do_sample=True,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                repetition_penalty=REPETITION_PENALTY,
                pad_token_id=tokenizer.pad_token_id,
                # REMOVED eos_token_id - let it generate full chunk, we'll check EOS manually
                use_cache=True,
            )
            
            # Extract newly generated tokens
            new_tokens = batch_output[0][current_ids.shape[1]:].tolist()
            batch_time = time.time() - batch_start
            total_forward_time += batch_time
            
            if not new_tokens:
                break
            
            # Decode tokens to text for detailed logging
            try:
                decoded_text = tokenizer.decode(new_tokens, skip_special_tokens=False)
                # Also get individual token strings for detailed inspection
                token_strings = tokenizer.convert_ids_to_tokens(new_tokens, skip_special_tokens=False)
                logger.info(f"🔄 Batch {iteration_count}: Generated {len(new_tokens)} tokens (total so far: {total_tokens + len(new_tokens)})")
                logger.info(f"📝 Decoded text chunk: {repr(decoded_text)}")
                logger.info(f"🔤 Token breakdown: {token_strings[:20]}{'...' if len(token_strings) > 20 else ''}")
                logger.info(f"🔢 Token IDs: {new_tokens[:20]}{'...' if len(new_tokens) > 20 else ''}")
            except Exception as e:
                logger.warning(f"Failed to decode tokens: {e}")
                logger.info(f"🔄 Batch {iteration_count}: Generated {len(new_tokens)} tokens (total so far: {total_tokens + len(new_tokens)})")
            
            # Check for EOS
            if END_OF_SPEECH_TOKEN in new_tokens or END_OF_AI_TOKEN in new_tokens:
                eos_idx = len(new_tokens)
                for i, token in enumerate(new_tokens):
                    if token in [END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN]:
                        eos_idx = i
                        break
                new_tokens = new_tokens[:eos_idx]
                if not new_tokens:
                    break
            
            # Update state
            generated_count += len(new_tokens)
            total_tokens += len(new_tokens)
            current_ids = batch_output  # Use full output for next iteration
            
            # Track tokens for stats
            recent_tokens.extend(new_tokens)
            if len(recent_tokens) > 200:
                recent_tokens = recent_tokens[-200:]
            
            # Calculate per-token time for stats
            avg_token_time = batch_time / len(new_tokens) if new_tokens else 0
            for _ in new_tokens:
                token_times.append(avg_token_time)
            
            # Process tokens and extract SNAC tokens
            for token_idx, next_token_id in enumerate(new_tokens):
                # Log each token as it's processed
                try:
                    token_text = tokenizer.decode([next_token_id], skip_special_tokens=False)
                    token_string = tokenizer.convert_ids_to_tokens([next_token_id], skip_special_tokens=False)[0]
                    is_snac = token_min <= next_token_id < token_max
                    logger.debug(
                        f"  Token {token_idx}: ID={next_token_id}, text={repr(token_text)}, "
                        f"token_str={token_string}, is_snac={is_snac}"
                    )
                except Exception as e:
                    logger.debug(f"  Token {token_idx}: ID={next_token_id}, decode_error={e}")
                
                # Track text tokens (non-SNAC tokens)
                if not (token_min <= next_token_id < token_max):
                    text_token_buffer.append(next_token_id)
                
                # Extract SNAC tokens immediately and decode when ready
                if token_min <= next_token_id < token_max:
                    snac_token_buffer.append(next_token_id)
                    
                    # Decode when we have enough tokens (streaming)
                    if len(snac_token_buffer) >= min_chunk_size:
                        usable = (len(snac_token_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
                        if usable >= min_chunk_size:
                            chunk_tokens = snac_token_buffer[:usable]
                            snac_token_buffer = snac_token_buffer[usable:]
                            
                            # Get text tokens associated with this audio chunk
                            # Use recent text tokens from the buffer
                            chunk_text_tokens = text_token_buffer.copy()
                            text_token_buffer.clear()  # Clear after using
                            
                            try:
                                decoding_chunk_start = time.time()
                                
                                # Simple decode - no modifications that could cause noise
                                audio_chunk = _decode_snac_tokens_streaming(chunk_tokens, use_sliding_window=False)
                                
                                # Validate decoded audio
                                if len(audio_chunk) == 0:
                                    logger.error(f"Empty audio chunk from {len(chunk_tokens)} tokens!")
                                    continue
                                
                                decoding_chunk_time = time.time() - decoding_chunk_start
                                
                                # Calculate time since last chunk
                                time_since_last_chunk = time.time() - last_chunk_time
                                
                                total_decoded += len(chunk_tokens)
                                chunk_count += 1
                                
                                # GPU memory info
                                gpu_info = ""
                                if torch.cuda.is_available():
                                    allocated = torch.cuda.memory_allocated() / 1e9
                                    reserved = torch.cuda.memory_reserved() / 1e9
                                    total = torch.cuda.get_device_properties(0).total_memory / 1e9
                                    utilization = allocated / total * 100
                                    gpu_info = f" | GPU: {allocated:.2f}GB/{total:.2f}GB ({utilization:.1f}%)"
                                
                                if first_chunk_time is None:
                                    first_chunk_time = time.time() - start_time
                                    logger.info(
                                        f"🎵 First audio chunk ready in {first_chunk_time:.3f}s (TTFB) - "
                                        f"Batched generation for seamless playback!"
                                    )
                                
                                audio_duration = len(audio_chunk) / SAMPLE_RATE
                                
                                # Get text context for this audio chunk
                                chunk_text_context = ""
                                if chunk_text_tokens:
                                    try:
                                        chunk_text_context = tokenizer.decode(chunk_text_tokens, skip_special_tokens=False)
                                    except Exception:
                                        pass
                                
                                # Log chunk info
                                logger.info(
                                    f"Chunk {chunk_count}: {len(chunk_tokens)} tokens -> "
                                    f"{audio_duration:.2f}s audio | "
                                    f"Decode: {decoding_chunk_time*1000:.1f}ms | "
                                    f"Time since last: {time_since_last_chunk*1000:.1f}ms{gpu_info}"
                                )
                                if chunk_text_context:
                                    logger.info(f"   📝 Associated text: {repr(chunk_text_context)}")
                                
                                # Check for gaps
                                if time_since_last_chunk > 0.2:  # More than 200ms gap
                                    logger.warning(
                                        f"⚠️ Gap: {time_since_last_chunk*1000:.1f}ms between chunks"
                                    )
                                
                                last_chunk_time = time.time()
                                
                                yield audio_chunk
                            except Exception as e:
                                logger.error(f"Failed to decode chunk: {e}")
                                snac_token_buffer = chunk_tokens + snac_token_buffer
                                break
            
            # Break if EOS was found
            if END_OF_SPEECH_TOKEN in new_tokens or END_OF_AI_TOKEN in new_tokens:
                eos_found = True
                logger.info(f"EOS found in streaming, stopping after {iteration_count} iterations")
                break
                
            # No token limit - generate until EOS token is found naturally
    
    # Decode any remaining tokens
    if len(snac_token_buffer) >= TOKENS_PER_STEP:
        usable = (len(snac_token_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
        if usable > 0:
            chunk_tokens = snac_token_buffer[:usable]
            try:
                # Decode final chunk without sliding window
                audio_chunk = _decode_snac_tokens_streaming(chunk_tokens, use_sliding_window=False)
                total_decoded += len(chunk_tokens)
                chunk_count += 1
                logger.info(f"Final chunk {chunk_count}: {len(audio_chunk)/SAMPLE_RATE:.2f}s audio")
                yield audio_chunk
            except Exception as e:
                logger.warning(f"Failed to decode final chunk: {e}")
    
    generation_time = time.time() - generation_start
    total_time = time.time() - start_time
    
    # Calculate detailed timing statistics
    if token_times:
        avg_token_time = sum(token_times) / len(token_times)
        min_token_time = min(token_times)
        max_token_time = max(token_times)
        tokens_per_second = len(token_times) / generation_time if generation_time > 0 else 0
        forward_pct = (total_forward_time / generation_time * 100) if generation_time > 0 else 0
        sampling_pct = (total_sampling_time / generation_time * 100) if generation_time > 0 else 0
    else:
        avg_token_time = min_token_time = max_token_time = tokens_per_second = 0
        forward_pct = sampling_pct = 0
    
    # Log GPU utilization
    if torch.cuda.is_available():
        peak_memory = torch.cuda.max_memory_allocated() / 1e9
        current_memory = torch.cuda.memory_allocated() / 1e9
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        utilization_pct = (peak_memory / total_memory) * 100
        logger.info(
            f"GPU Memory: Peak={peak_memory:.2f} GB, Current={current_memory:.2f} GB, "
            f"Total={total_memory:.2f} GB, Utilization={utilization_pct:.1f}%"
        )
    
    if first_chunk_time:
        logger.info(
            f"✅ Streaming completed: TTFB={first_chunk_time:.3f}s, "
            f"generation={generation_time:.2f}s, total={total_time:.2f}s"
        )
        logger.info(
            f"📊 Token generation stats: {total_tokens} tokens, "
            f"avg={avg_token_time*1000:.1f}ms/token (min={min_token_time*1000:.1f}ms, max={max_token_time*1000:.1f}ms), "
            f"speed={tokens_per_second:.1f} tok/s"
        )
        logger.info(
            f"⏱️  Time breakdown: forward={total_forward_time*1000:.0f}ms ({forward_pct:.1f}%), "
            f"sampling={total_sampling_time*1000:.0f}ms ({sampling_pct:.1f}%)"
        )
        logger.info(
            f"🎵 Audio output: {chunk_count} chunks, {total_decoded} SNAC tokens decoded"
        )
    else:
        logger.warning("No audio chunks were generated!")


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
    """Non-streaming endpoint that generates in chunks and concatenates all audio."""
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    speaker = payload.get("speaker") or "kavya"

    if not text:
        return jsonify({"error": "Text is required."}), 400

    if speaker not in SPEAKERS:
        return jsonify({"error": f"Speaker '{speaker}' is not available."}), 400

    # Preprocess Hinglish text (convert Romanized Hindi to Devanagari)
    use_preprocessor = payload.get("preprocess", True)  # Enable by default
    if use_preprocessor:
        preprocessor = get_preprocessor()
        text = preprocessor.preprocess(text, strategy="hybrid")
        logger.info(f"Preprocessed text: {text[:100]}...")

    transliterated_text = transliterate_mixed_text(text)

    try:
        # Generate in chunks and concatenate all audio pieces
        audio_chunks = []
        for audio_chunk in generate_speech(transliterated_text, speaker):
            audio_chunks.append(audio_chunk)
        
        # Concatenate all chunks into single audio array
        if audio_chunks:
            audio = np.concatenate(audio_chunks)
        else:
            return jsonify({"error": "No audio generated."}), 500
            
    except Exception as exc:
        logger.exception("TTS generation failed")
        return jsonify({"error": str(exc)}), 500

    buffer = io.BytesIO()
    # soundfile expects shape (n_samples,) or (n_samples, channels)
    try:
        import soundfile as sf
    except ImportError as exc:  # pragma: no cover - defensive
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
    """Streaming TTS endpoint that sends audio chunks as they're generated (chunked generation)."""
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    speaker = payload.get("speaker") or "kavya"

    if not text:
        return jsonify({"error": "Text is required."}), 400

    if speaker not in SPEAKERS:
        return jsonify({"error": f"Speaker '{speaker}' is not available."}), 400

    # Preprocess Hinglish text (convert Romanized Hindi to Devanagari)
    use_preprocessor = payload.get("preprocess", True)  # Enable by default
    if use_preprocessor:
        preprocessor = get_preprocessor()
        text = preprocessor.preprocess(text, strategy="hybrid")
        logger.info(f"Preprocessed text: {text[:100]}...")

    transliterated_text = transliterate_mixed_text(text)

    def generate_audio_stream():
        """Generator that yields raw PCM audio chunks as JSON for easy parsing."""
        chunk_count = 0
        total_samples = 0
        start_time = time.time()

        try:
            # Send metadata first (sample rate, format info)
            metadata = {
                "type": "metadata",
                "sample_rate": SAMPLE_RATE,
                "format": "float32",
                "channels": 1
            }
            yield (json.dumps(metadata) + "\n").encode("utf-8")

            # Use the chunked generation function (generates 70 tokens at a time for optimal streaming)
            last_yield_time = time.time()
            for audio_chunk in generate_speech(transliterated_text, speaker):
                chunk_count += 1
                total_samples += len(audio_chunk)
                
                # Track timing between yields to identify gaps
                current_yield_time = time.time()
                time_since_last_yield = current_yield_time - last_yield_time
                last_yield_time = current_yield_time

                # Convert float32 numpy array to bytes
                audio_bytes = audio_chunk.tobytes()
                
                # Send chunk as JSON: { "type": "audio", "data": base64_encoded_bytes, "samples": count }
                chunk_info = {
                    "type": "audio",
                    "samples": len(audio_chunk),
                    "data": base64.b64encode(audio_bytes).decode("ascii")
                }
                chunk_json = json.dumps(chunk_info) + "\n"
                yield chunk_json.encode("utf-8")

                chunk_duration = len(audio_chunk) / SAMPLE_RATE
                logger.info(
                    f"📤 Sent chunk {chunk_count}: {len(audio_chunk)} samples ({chunk_duration:.3f}s audio) | "
                    f"Time since last yield: {time_since_last_yield*1000:.1f}ms"
                )

            total_time = time.time() - start_time
            total_duration = total_samples / SAMPLE_RATE
            logger.info(
                f"Streaming completed: {chunk_count} chunks, {total_duration:.2f}s audio, "
                f"{total_time:.2f}s total time"
            )

        except Exception as exc:
            logger.exception("Streaming TTS generation failed")
            # Send error message
            error_msg = json.dumps({"type": "error", "message": str(exc)}) + "\n"
            yield error_msg.encode("utf-8")
            raise

    response = Response(
        generate_audio_stream(),
        mimetype="application/x-ndjson",  # Newline-delimited JSON
        headers={
            "X-Transliterated-Text": base64.b64encode(transliterated_text.encode("utf-8")).decode("ascii"),
            "Transfer-Encoding": "chunked",
            "Cache-Control": "no-cache",
        },
    )
    return response


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8002, debug=True)
