"""Speech generation functions for TTS."""

import logging
import queue
import threading
import time
from typing import Generator, List, Optional

import numpy as np
import torch

from ml.config import (
    SPEAKERS,
    SAMPLE_RATE,
    END_OF_SPEECH_TOKEN,
    END_OF_AI_TOKEN,
    START_OF_HUMAN_TOKEN,
    END_OF_HUMAN_TOKEN,
    START_OF_AI_TOKEN,
    START_OF_SPEECH_TOKEN,
    AUDIO_CODE_BASE_OFFSET,
    TOKENS_PER_STEP,
    CODEBOOK_SIZE,
    HIERARCHY_LEVELS,
)
from ml.model_loader import get_models

logger = logging.getLogger(__name__)


def _build_prompt_tokens(text: str, speaker: str, tokenizer) -> List[int]:
    """Build prompt tokens for the model."""
    prompt = f"<spk_{speaker}> {text}"
    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=False)

    return [
        START_OF_HUMAN_TOKEN,
        *prompt_tokens,
        END_OF_HUMAN_TOKEN,
        START_OF_AI_TOKEN,
        START_OF_SPEECH_TOKEN,
    ]


def _decode_snac_tokens(snac_tokens: List[int], snac_model) -> np.ndarray:
    """Decode SNAC tokens to audio.
    
    Args:
        snac_tokens: List of SNAC token IDs (must be divisible by TOKENS_PER_STEP)
        snac_model: SNAC decoder model
        
    Returns:
        Audio as float32 numpy array
    """
    if not snac_tokens:
        raise ValueError("No audio tokens provided.")

    # Ensure we have complete windows
    usable_length = (len(snac_tokens) // TOKENS_PER_STEP) * TOKENS_PER_STEP
    if usable_length == 0:
        raise ValueError("Not enough tokens for a complete window.")
    
    snac_tokens = snac_tokens[:usable_length]

    # Calculate codebook offsets
    llm_codebook_offsets = [
        AUDIO_CODE_BASE_OFFSET + i * CODEBOOK_SIZE for i in range(TOKENS_PER_STEP)
    ]
    
    # Extract hierarchical codes
    codes_lvl = [[] for _ in range(HIERARCHY_LEVELS)]
    num_windows = len(snac_tokens) // TOKENS_PER_STEP
    
    for i in range(num_windows):
        start_idx = i * TOKENS_PER_STEP
        window = snac_tokens[start_idx:start_idx + TOKENS_PER_STEP]
        
        codes_lvl[0].append(window[0] - llm_codebook_offsets[0])
        codes_lvl[1].append(window[1] - llm_codebook_offsets[1])
        codes_lvl[1].append(window[4] - llm_codebook_offsets[4])
        codes_lvl[2].append(window[2] - llm_codebook_offsets[2])
        codes_lvl[2].append(window[3] - llm_codebook_offsets[3])
        codes_lvl[2].append(window[5] - llm_codebook_offsets[5])
        codes_lvl[2].append(window[6] - llm_codebook_offsets[6])

    # Convert to tensors
    snac_device = next(snac_model.parameters()).device
    logger.info(f"SNAC model loaded on device: {snac_device}")
    hierarchical_codes = [
        torch.tensor(level_codes, dtype=torch.int32, device=snac_device).unsqueeze(0)
        for level_codes in codes_lvl
    ]

    # Decode with SNAC
    snac_model.eval()
    with torch.no_grad():
        audio_hat = snac_model.decode(hierarchical_codes)

    # Convert to numpy and normalize
    audio = audio_hat.squeeze().clamp(-1.0, 1.0).cpu().numpy()
    
    # Handle NaN/Inf
    if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    
    return np.asarray(audio, dtype=np.float32)


def generate_speech_streaming_simple(text: str, speaker: str) -> Generator[np.ndarray, None, None]:
    """Stream audio chunks with low latency using parallel generation and decoding.
    
    Generates tokens in small batches while decoding happens in parallel,
    providing faster time-to-first-chunk and better throughput.
    
    Args:
        text: Input text to synthesize
        speaker: Speaker ID (must be in SPEAKERS)
        
    Yields:
        np.ndarray: Audio chunks (float32, mono, SAMPLE_RATE Hz)
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'. Available: {list(SPEAKERS.keys())}")
    
    # Load models
    model, tokenizer, snac_model, device, pad_token_id = get_models()
    
    # Build input prompt
    input_tokens = _build_prompt_tokens(text, speaker, tokenizer)
    current_ids = torch.tensor([input_tokens], device=device, dtype=torch.long)
    
    # Token range for SNAC audio codes
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE
    
    # Configuration for streaming
    BATCH_SIZE = 42  # Generate 6 windows at a time
    DECODE_WINDOWS = 6  # Decode 6 windows (42 tokens ≈ 0.51s audio)
    DECODE_THRESHOLD = TOKENS_PER_STEP * DECODE_WINDOWS
    MAX_TOKENS = 2000
    
    # Queues for parallel processing
    token_queue: queue.Queue = queue.Queue(maxsize=10)  # Buffer up to 10 chunks
    audio_queue: queue.Queue = queue.Queue()
    generation_done = threading.Event()
    decoder_done = threading.Event()
    decoder_error: Optional[Exception] = None
    
    snac_buffer: List[int] = []
    total_tokens = 0
    chunk_count = 0
    
    logger.info(f"Starting parallel streaming TTS | Speaker: '{speaker}' | Text: {len(text)} chars")
    start_time = time.time()
    
    def decoder_worker():
        """Worker thread that continuously decodes tokens from the queue."""
        nonlocal decoder_error
        try:
            while True:
                if generation_done.is_set() and token_queue.empty():
                    break
                
                try:
                    time_start = time.time()
                    chunk_tokens = token_queue.get(timeout=0.1)
                    if chunk_tokens is None:
                        break
                    time_end = time.time()
                    logger.info(f"Time taken to get tokens: {time_end - time_start} seconds")
                    try:
                        time_start = time.time()
                        audio_chunk = _decode_snac_tokens(chunk_tokens, snac_model)
                        time_end = time.time()
                        logger.info(f"Time taken to decode {len(chunk_tokens)} tokens: {time_end - time_start} seconds")
                        if audio_chunk is not None and len(audio_chunk) > 0:
                            audio_queue.put(audio_chunk)
                    except Exception as e:
                        logger.error(f"Failed to decode chunk: {e}")
                        decoder_error = e
                    
                    token_queue.task_done()
                except queue.Empty:
                    continue
        except Exception as e:
            logger.error(f"Decoder thread error: {e}")
            decoder_error = e
        finally:
            decoder_done.set()
            logger.info("Decoder thread finished")
    
    # Start decoder thread
    decoder_thread = threading.Thread(target=decoder_worker, daemon=True)
    decoder_thread.start()
    
    try:
        with torch.inference_mode():
            logger.info("Starting generation loop")
            while total_tokens < MAX_TOKENS:
                time_start = time.time()
                logger.info(f"Generating tokens... {total_tokens} / {MAX_TOKENS}")
                # Generate small batch of tokens for low latency
                output = model.generate(
                    current_ids,
                    max_new_tokens=BATCH_SIZE,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_token_id,
                    eos_token_id=END_OF_SPEECH_TOKEN,
                )
                
                # Handle different return types from model.generate()
                if isinstance(output, torch.Tensor):
                    output_tensor = output
                elif isinstance(output, (tuple, list)) and len(output) > 0:
                    output_tensor = output[0]
                else:
                    raise ValueError(f"Unexpected output type: {type(output)}")
                
                # Extract new tokens
                new_tokens = output_tensor[0, current_ids.shape[1]:].tolist()

                time_end = time.time()
                logger.info(f"Time taken to generate {len(new_tokens)} tokens: {time_end - time_start} seconds")
                
                if not new_tokens:
                    logger.warning("No new tokens generated")
                    break
                
                total_tokens += len(new_tokens)
                
                # Debug: Log first batch of tokens to see what model is generating
                if total_tokens <= 100:
                    logger.info(f"Generated tokens (first 20): {new_tokens[:20]}")
                    logger.info(f"Token range for SNAC: [{token_min}, {token_max})")
                
                # Check for EOS token
                eos_found = False
                for i, tid in enumerate(new_tokens):
                    if tid in [END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN]:
                        new_tokens = new_tokens[:i]
                        eos_found = True
                        logger.info(f"EOS token found at position {i}")
                        break
                
                # Extract SNAC tokens (audio codes)
                snac_tokens = [t for t in new_tokens if token_min <= t < token_max]
                
                # Debug: Log if no SNAC tokens found
                if not snac_tokens and new_tokens:
                    non_snac = [t for t in new_tokens if not (token_min <= t < token_max)]
                    logger.warning(f"No SNAC tokens in batch! Sample non-SNAC tokens: {non_snac[:10]}")
                
                snac_buffer.extend(snac_tokens)
                
                # Send token chunks to decoder queue (non-blocking)
                while len(snac_buffer) >= DECODE_THRESHOLD:
                    chunk_tokens = snac_buffer[:DECODE_THRESHOLD]
                    snac_buffer = snac_buffer[DECODE_THRESHOLD:]
                    
                    try:
                        token_queue.put(chunk_tokens, block=False)
                    except queue.Full:
                        # If queue is full, wait a bit and try again
                        # This shouldn't happen often with proper sizing
                        logger.warning("Token queue full, waiting...")
                        token_queue.put(chunk_tokens, block=True)
                
                # Yield any available audio chunks while generating
                while True:
                    try:
                        audio_chunk = audio_queue.get_nowait()
                        chunk_count += 1
                        yield audio_chunk
                    except queue.Empty:
                        break
                
                if eos_found:
                    logger.info(f"EOS found after {total_tokens} tokens")
                    break
                
                # Update for next iteration (KV cache is preserved)
                current_ids = output_tensor
            
            # Process remaining buffer
            if len(snac_buffer) >= TOKENS_PER_STEP:
                usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
                try:
                    token_queue.put(snac_buffer[:usable], block=True)
                except Exception as e:
                    logger.error(f"Failed to queue final chunk: {e}")
        
        # Signal generation is done
        generation_done.set()
        
        # Wait for decoder to finish processing remaining tokens
        token_queue.join()  # Wait for all queued items to be processed
        
        # Yield any remaining audio chunks
        while not audio_queue.empty() or not decoder_done.is_set():
            try:
                audio_chunk = audio_queue.get(timeout=0.1)
                chunk_count += 1
                yield audio_chunk
            except queue.Empty:
                # If queue is empty and decoder is done, we're finished
                if decoder_done.is_set() and token_queue.empty():
                    break
                # Otherwise, wait a bit more for decoder to process
                continue
        
        # Check for decoder errors
        if decoder_error:
            raise decoder_error
        
        # Wait for decoder thread to finish
        decoder_thread.join(timeout=5.0)
        
    except Exception as e:
        logger.error(f"Generation error: {e}")
        generation_done.set()
        raise
    finally:
        # Ensure decoder thread finishes
        generation_done.set()
        if decoder_thread.is_alive():
            decoder_thread.join(timeout=2.0)
    
    total_time = time.time() - start_time
    logger.info(f"Parallel streaming complete: {chunk_count} chunks, {total_tokens} tokens, {total_time:.2f}s")


def generate_speech_complete(text: str, speaker: str) -> np.ndarray:
    """Generate complete audio at once (non-streaming).
    
    Args:
        text: Input text to synthesize
        speaker: Speaker ID (must be in SPEAKERS)
        
    Returns:
        Complete audio as float32 numpy array
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")
    
    model, tokenizer, snac_model, device, pad_token_id = get_models()
    
    # Build input prompt
    input_tokens = _build_prompt_tokens(text, speaker, tokenizer)
    input_ids = torch.tensor([input_tokens], device=device, dtype=torch.long)
    
    # Token range for SNAC audio codes
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE
    
    logger.info(f"Starting complete TTS | Speaker: '{speaker}' | Text: {len(text)} chars")
    start_time = time.time()
    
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
        
        # Handle different return types
        if isinstance(output, torch.Tensor):
            output_tensor = output
        elif isinstance(output, (tuple, list)) and len(output) > 0:
            output_tensor = output[0]
        else:
            raise ValueError(f"Unexpected output type: {type(output)}")
        
        # Extract generated tokens
        generated_tokens = output_tensor[0, input_ids.shape[1]:].tolist()
        
        # Extract SNAC tokens
        snac_tokens = [t for t in generated_tokens if token_min <= t < token_max]
        
        if not snac_tokens:
            raise ValueError("No SNAC tokens generated")
        
        # Decode all at once
        audio = _decode_snac_tokens(snac_tokens, snac_model)
    
    total_time = time.time() - start_time
    audio_duration = len(audio) / SAMPLE_RATE
    logger.info(f"Complete TTS done: {audio_duration:.2f}s audio in {total_time:.2f}s")
    
    return audio
