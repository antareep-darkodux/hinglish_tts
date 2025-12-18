"""Speech generation functions for TTS."""

import logging
import time
from typing import Dict, Generator, List

import numpy as np
import torch

from ml.config import (
    SPEAKERS,
    SAMPLE_RATE,
    START_OF_SPEECH_TOKEN,
    END_OF_SPEECH_TOKEN,
    END_OF_AI_TOKEN,
    START_OF_HUMAN_TOKEN,
    END_OF_HUMAN_TOKEN,
    START_OF_AI_TOKEN,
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

    input_tokens = [
        START_OF_HUMAN_TOKEN,
        *prompt_tokens,
        END_OF_HUMAN_TOKEN,
        START_OF_AI_TOKEN,
        START_OF_SPEECH_TOKEN,
    ]

    return input_tokens


def _decode_snac_tokens(snac_tokens: List[int], snac_model) -> np.ndarray:
    """Decode a complete list of SNAC tokens to audio."""
    if not snac_tokens:
        raise ValueError("Model did not return any audio tokens.")

    usable_length = (len(snac_tokens) // TOKENS_PER_STEP) * TOKENS_PER_STEP
    if usable_length != len(snac_tokens):
        discarded = len(snac_tokens) - usable_length
        logger.warning(f"⚠️ Discarding {discarded} tokens (have {len(snac_tokens)}, using {usable_length}) - this may cause audio breaks!")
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


def generate_speech_streaming_simple(text: str, speaker: str) -> Generator[np.ndarray, None, None]:
    """Simplified streaming with small batches (7 tokens at a time).
    
    This is the most reliable approach - generates 7 tokens at a time (1 SNAC step)
    which gives low latency while being very stable.
    
    RECOMMENDED: Use this for production - it's reliable and fast.
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")
    
    model, tokenizer, snac_model, device, pad_token_id = get_models()
    
    start_time = time.time()
    logger.info(f"Starting simple batched streaming for speaker '{speaker}'")
    
    # Build input prompt
    input_tokens = _build_prompt_tokens(text, speaker, tokenizer)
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

            logger.info(f"Batch generation took {batch_time:.3f}s")
            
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
            if batch_snac_tokens:
                logger.debug(f"Iteration {iteration}: Extracted {len(batch_snac_tokens)} SNAC tokens from {len(new_tokens)} total tokens")
            snac_buffer.extend(batch_snac_tokens)
            logger.debug(f"Buffer now has {len(snac_buffer)} tokens ({len(snac_buffer) // TOKENS_PER_STEP} complete chunks, {len(snac_buffer) % TOKENS_PER_STEP} remainder)")
            
            # Decode all complete chunks from buffer and yield them quickly
            # This minimizes delays between chunk arrivals for smoother playback
            chunks_to_yield = []
            while len(snac_buffer) >= TOKENS_PER_STEP:
                usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
                chunk_tokens = snac_buffer[:usable]
                snac_buffer = snac_buffer[usable:]
                
                try:
                    decode_start = time.time()
                    audio_chunk = _decode_snac_tokens(chunk_tokens, snac_model)
                    decode_time = time.time() - decode_start
                    
                    # Validate audio chunk before yielding
                    if audio_chunk is None or len(audio_chunk) == 0:
                        logger.error(f"❌ CRITICAL: Empty audio chunk from {len(chunk_tokens)} tokens! This will cause audio breaks!")
                        logger.error(f"Token IDs: {chunk_tokens[:14]}...")  # Log first few tokens
                        # Don't skip - this is a critical error that needs investigation
                        # Instead, create silence to prevent breaks
                        audio_chunk = np.zeros(int(SAMPLE_RATE * 0.1), dtype=np.float32)  # 100ms silence
                        logger.warning(f"Replaced with {len(audio_chunk)} samples of silence")
                    
                    # Ensure audio is valid (no NaN, Inf, or invalid values)
                    if np.any(np.isnan(audio_chunk)) or np.any(np.isinf(audio_chunk)):
                        logger.warning(f"Audio chunk contains NaN/Inf, fixing...")
                        audio_chunk = np.nan_to_num(audio_chunk, nan=0.0, posinf=1.0, neginf=-1.0)
                    
                    # Ensure audio is in valid range
                    audio_chunk = np.clip(audio_chunk, -1.0, 1.0)
                    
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
                    logger.error(f"❌ CRITICAL: Decode failed for {len(chunk_tokens)} tokens: {e}", exc_info=True)
                    logger.error(f"Token IDs that failed: {chunk_tokens[:14]}...")  # Log first few tokens
                    # CRITICAL: Don't skip - this causes audio breaks!
                    # Instead, try to decode with error recovery or create silence
                    try:
                        # Try decoding with just the first complete window if we have enough
                        if len(chunk_tokens) >= TOKENS_PER_STEP:
                            logger.warning(f"Attempting recovery decode with first {TOKENS_PER_STEP} tokens")
                            audio_chunk = _decode_snac_tokens(chunk_tokens[:TOKENS_PER_STEP], snac_model)
                            if audio_chunk is not None and len(audio_chunk) > 0:
                                audio_chunk = np.clip(audio_chunk, -1.0, 1.0)
                                chunks_to_yield.append(audio_chunk)
                                logger.info(f"Recovery decode succeeded, yielded {len(audio_chunk)} samples")
                            else:
                                raise ValueError("Recovery decode produced empty audio")
                        else:
                            raise ValueError("Not enough tokens for recovery")
                    except Exception as recovery_error:
                        logger.error(f"Recovery decode also failed: {recovery_error}")
                        # Last resort: create silence to prevent breaks
                        silence_duration = 0.1  # 100ms
                        audio_chunk = np.zeros(int(SAMPLE_RATE * silence_duration), dtype=np.float32)
                        chunks_to_yield.append(audio_chunk)
                        logger.warning(f"Created {len(audio_chunk)} samples of silence to prevent break")
            
            # Yield all decoded chunks in quick succession
            for audio_chunk in chunks_to_yield:
                yield audio_chunk
            
            # Update for next iteration
            current_ids = output
            
            if eos_found:
                break
        
        # Decode any remaining tokens in buffer
        if len(snac_buffer) > 0:
            if len(snac_buffer) >= TOKENS_PER_STEP:
                usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
                if usable > 0:
                    try:
                        audio_chunk = _decode_snac_tokens(snac_buffer[:usable], snac_model)
                        
                        # Validate final chunk
                        if audio_chunk is not None and len(audio_chunk) > 0:
                            # Ensure audio is valid
                            if np.any(np.isnan(audio_chunk)) or np.any(np.isinf(audio_chunk)):
                                audio_chunk = np.nan_to_num(audio_chunk, nan=0.0, posinf=1.0, neginf=-1.0)
                            audio_chunk = np.clip(audio_chunk, -1.0, 1.0)
                            
                            chunk_count += 1
                            audio_duration = len(audio_chunk) / SAMPLE_RATE
                            logger.info(f"Final chunk {chunk_count}: {audio_duration:.3f}s audio")
                            yield audio_chunk
                        else:
                            logger.error(f"❌ Final chunk is empty from {usable} tokens - this will cause audio breaks!")
                    except Exception as e:
                        logger.error(f"❌ Final decode error: {e}", exc_info=True)
                        logger.error(f"Failed tokens: {snac_buffer[:14]}...")
            else:
                # Have tokens but not enough for a complete chunk
                remainder = len(snac_buffer)
                logger.warning(f"⚠️ {remainder} tokens remaining in buffer (need {TOKENS_PER_STEP}) - these will be lost and cause audio breaks!")
                logger.warning(f"Remaining tokens: {snac_buffer}")
    
    total_time = time.time() - start_time
    logger.info(
        f"✅ Simple streaming complete: TTFB={first_chunk_time:.3f}s, "
        f"Total={total_time:.3f}s, {chunk_count} chunks, {total_tokens} tokens"
    )


def generate_speech_complete(text: str, speaker: str) -> np.ndarray:
    """Non-streaming generation - generates complete audio at once.
    
    Use this for the /api/tts endpoint (non-streaming).
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")
    
    model, tokenizer, snac_model, device, pad_token_id = get_models()
    
    start_time = time.time()
    logger.info(f"Starting complete generation for speaker '{speaker}'")
    
    # Build input prompt
    input_tokens = _build_prompt_tokens(text, speaker, tokenizer)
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
        audio = _decode_snac_tokens(snac_tokens, snac_model)
    
    total_time = time.time() - start_time
    audio_duration = len(audio) / SAMPLE_RATE
    logger.info(f"✅ Complete generation: {total_time:.3f}s for {audio_duration:.2f}s audio")
    
    return audio

