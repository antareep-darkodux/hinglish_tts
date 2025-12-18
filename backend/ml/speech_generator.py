"""Speech generation functions for TTS."""

import logging
import time
from typing import Generator, List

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
    """Stream audio chunks with low latency.
    
    Generates tokens in small batches for faster time-to-first-chunk,
    decodes and yields audio as soon as possible.
    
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
    
    snac_buffer: List[int] = []
    total_tokens = 0
    chunk_count = 0
    
    logger.info(f"Starting streaming TTS | Speaker: '{speaker}' | Text: {len(text)} chars")
    start_time = time.time()
    
    with torch.inference_mode():
        while total_tokens < MAX_TOKENS:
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
            
            # Decode and yield small chunks frequently for low latency
            while len(snac_buffer) >= DECODE_THRESHOLD:
                # Take only DECODE_THRESHOLD tokens (small chunks)
                chunk_tokens = snac_buffer[:DECODE_THRESHOLD]
                snac_buffer = snac_buffer[DECODE_THRESHOLD:]
                
                try:
                    audio_chunk = _decode_snac_tokens(chunk_tokens, snac_model)
                    if audio_chunk is not None and len(audio_chunk) > 0:
                        chunk_count += 1
                        yield audio_chunk
                except Exception as e:
                    logger.error(f"Failed to decode chunk: {e}")
            
            if eos_found:
                logger.info(f"EOS found after {total_tokens} tokens")
                break
            
            # Update for next iteration (KV cache is preserved)
            current_ids = output_tensor
        
        # Process remaining buffer
        if len(snac_buffer) >= TOKENS_PER_STEP:
            usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
            try:
                audio_chunk = _decode_snac_tokens(snac_buffer[:usable], snac_model)
                if audio_chunk is not None and len(audio_chunk) > 0:
                    chunk_count += 1
                    yield audio_chunk
            except Exception as e:
                logger.error(f"Failed to decode final chunk: {e}")
    
    total_time = time.time() - start_time
    logger.info(f"Streaming complete: {chunk_count} chunks, {total_tokens} tokens, {total_time:.2f}s")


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
