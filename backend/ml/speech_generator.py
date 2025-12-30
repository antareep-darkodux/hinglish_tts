"""Speech generation functions for TTS with vLLM streaming support."""

import asyncio
import logging
import queue
import threading
import time
from typing import AsyncGenerator, Generator, List, Optional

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
from ml.model_loader import get_models, is_using_vllm

logger = logging.getLogger(__name__)

# Global variables to hold the single background loop for vLLM
# CRITICAL: vLLM AsyncLLM requires a single, persistent event loop
# Creating/closing loops per request causes EngineDeadError
_vllm_loop = None
_vllm_loop_thread = None
_vllm_loop_lock = threading.Lock()


def start_vllm_background_loop():
    """Starts a single, permanent asyncio loop in a separate thread.
    
    This loop must persist for the lifetime of the application.
    vLLM's AsyncLLM engine attaches its internal state to the event loop,
    so closing/recreating loops between requests causes EngineDeadError.
    
    Returns:
        The persistent event loop
    """
    global _vllm_loop, _vllm_loop_thread
    
    with _vllm_loop_lock:
        if _vllm_loop is not None and _vllm_loop.is_running():
            return _vllm_loop
        
        logger.info("🚀 Starting vLLM Global Background Loop (persistent)")
        new_loop = asyncio.new_event_loop()
        _vllm_loop = new_loop
        
        def loop_runner():
            """Run the event loop forever in this thread."""
            asyncio.set_event_loop(new_loop)
            try:
                # Run forever so the loop doesn't close between requests
                new_loop.run_forever()
            except Exception as e:
                logger.error(f"vLLM background loop crashed: {e}", exc_info=True)
            finally:
                logger.warning("vLLM background loop stopped")
        
        _vllm_loop_thread = threading.Thread(target=loop_runner, daemon=True, name="vLLM-Loop")
        _vllm_loop_thread.start()
        
        # Give the loop a moment to start
        time.sleep(0.1)
        
        logger.info("✅ vLLM Global Background Loop Started")
        return _vllm_loop


def get_vllm_loop():
    """Get the persistent vLLM event loop.
    
    Returns:
        The vLLM event loop, or None if not started
    """
    return _vllm_loop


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

    usable_length = (len(snac_tokens) // TOKENS_PER_STEP) * TOKENS_PER_STEP
    if usable_length == 0:
        raise ValueError("Not enough tokens for a complete window.")
    
    snac_tokens = snac_tokens[:usable_length]

    llm_codebook_offsets = [
        AUDIO_CODE_BASE_OFFSET + i * CODEBOOK_SIZE for i in range(TOKENS_PER_STEP)
    ]
    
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

    snac_device = next(snac_model.parameters()).device
    hierarchical_codes = [
        torch.tensor(level_codes, dtype=torch.int32, device=snac_device).unsqueeze(0)
        for level_codes in codes_lvl
    ]

    snac_model.eval()
    with torch.no_grad():
        audio_hat = snac_model.decode(hierarchical_codes)

    audio = audio_hat.squeeze().clamp(-1.0, 1.0).cpu().numpy()
    
    if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
        audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    
    return np.asarray(audio, dtype=np.float32)


def _extract_snac_tokens(tokens: List[int]) -> List[int]:
    """Extract SNAC audio tokens from generated tokens.
    
    Args:
        tokens: List of token IDs
        
    Returns:
        List of SNAC token IDs only
    """
    token_min = AUDIO_CODE_BASE_OFFSET
    token_max = AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE
    return [t for t in tokens if token_min <= t < token_max]


def _generate_tokens_vllm_streaming(llm, prompt_tokens: List[int], max_tokens: int = 2000) -> Generator[List[int], None, None]:
    """Generate tokens using vLLM AsyncLLM with TRUE streaming.
    
    Uses a persistent global event loop to avoid EngineDeadError.
    vLLM's AsyncLLM requires a single, permanent event loop that persists
    across all requests. Creating/closing loops per request breaks the engine.
    
    Args:
        llm: vLLM AsyncLLM instance
        prompt_tokens: Input prompt token IDs
        max_tokens: Maximum tokens to generate
        
    Yields:
        Batches of newly generated token IDs (as they're generated)
    """
    import uuid
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    
    try:
        from vllm.v1.engine.async_llm import AsyncLLM
        is_async_llm = isinstance(llm, AsyncLLM)
    except ImportError:
        is_async_llm = False
    
    if not is_async_llm:
        #This will be used in default when async generation is not available or not getting used.
        logger.warning("LLM is not AsyncLLM, falling back to batch generation")
        from vllm import SamplingParams
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=0,  # Small temperature to allow variation and prevent repetition loops
            top_k=4,  # No. top k sampling
            top_p=0.9,  # Nucleus sampling for quality
            repetition_penalty=1.1,
            stop_token_ids=[END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN],
        )
        prompts = [{"prompt_token_ids": prompt_tokens}]
        outputs = llm.generate(prompts=prompts, sampling_params=sampling_params, use_tqdm=False)
        if outputs and outputs[0].outputs:
            all_tokens = list(outputs[0].outputs[0].token_ids)
            BATCH_SIZE = 42
            for i in range(0, len(all_tokens), BATCH_SIZE):
                yield all_tokens[i:i + BATCH_SIZE]
        return
    
    global _vllm_loop
    if _vllm_loop is None or not _vllm_loop.is_running():
        logger.info("vLLM loop not running, starting background loop...")
        start_vllm_background_loop()
    
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0,  # Small temperature to allow variation and prevent repetition loops
        top_k=4,  # No. top k sampling
        top_p=0.9,  # Nucleus sampling for quality
        repetition_penalty=1.1, 
        stop_token_ids=[END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN],
        output_kind=RequestOutputKind.DELTA,  # Use DELTA for true incremental streaming
    )
    
    request_id = f"tts-{uuid.uuid4().hex[:8]}"
    
    # Here I am using pass data safely between async and sync threads. Safest DS. Change later if better DS is found.
    result_queue = queue.Queue()
    SENTINEL = object()  # Sentinel to mark end of stream
    
    # Define the async task that will run on the PERMANENT loop
    async def generate_task():
        """Async task that runs on the persistent global loop."""
        vllm_gen = None
        try:
            prompt_input = {"prompt_token_ids": prompt_tokens}
            gen_start_time = time.time()
            last_token_count = 0
            
            logger.info(f"🔄 Starting async generation task on vLLM loop")
            
            # This 'llm' MUST be the same instance used across requests
            # It's bound to the persistent loop
            vllm_gen = llm.generate(
                prompt=prompt_input,
                sampling_params=sampling_params,
                request_id=request_id,
            )
            
            logger.info(f"🔄 Got vllm_gen iterator, starting async for loop")
            
            async for output in vllm_gen:
                logger.debug(f"🔄 Got output from vllm_gen: finished={output.finished}, outputs={len(output.outputs) if output.outputs else 0}")
                if output.outputs:
                    completion = output.outputs[0]
                    # With DELTA mode, token_ids contains only the NEW tokens
                    new_tokens = list(completion.token_ids)
                    token_count = len(new_tokens)
                    
                    if token_count > 0:
                        gen_end_time = time.time()
                        
                        if gen_start_time is not None:
                            gen_duration = gen_end_time - gen_start_time
                            logger.info(f"Time taken to generate {token_count} tokens: {gen_duration} seconds")
                        
                        gen_start_time = time.time()  # Start timing for next batch
                        
                        # Send data back to the main thread
                        logger.info(f"🔄 Putting {token_count} tokens into queue")
                        result_queue.put(new_tokens)
                        logger.info(f"🔄 Tokens put into queue successfully")
                
                if output.finished:
                    break
        except Exception as e:
            logger.error(f"vLLM Async Error: {e}", exc_info=True)
            error_type = type(e).__name__
            error_msg = str(e).lower()
            if "enginedead" in error_type.lower() or ("engine" in error_msg and "dead" in error_msg):
                logger.error("⚠️ vLLM engine appears to be dead. This may require restarting the server.")
                logger.error("This can happen if the engine crashed during a previous request.")
            # Pass the error object to the queue to raise it in main thread
            result_queue.put(e)
        finally:
            # CRITICAL: Always close the generator to clean up vLLM resources
            if vllm_gen is not None:
                try:
                    logger.debug("Closing vLLM generator")
                    await vllm_gen.aclose()
                except Exception as close_error:
                    logger.warning(f"Error closing vLLM generator: {close_error}")
            # Signal the main thread that we are done
            result_queue.put(SENTINEL)
    
    # Submit the task to the GLOBAL background loop safely
    logger.debug(f"Submitting vLLM generation task to persistent loop (request_id: {request_id})")
    future = asyncio.run_coroutine_threadsafe(generate_task(), _vllm_loop)
    
    # Consume the queue in the main thread (Blocking/Generator yield)
    try:
        while True:
            try:
                # Wait for data (30 second timeout to detect hangs)
                item = result_queue.get(timeout=30.0)
                
                if item is SENTINEL:
                    # Stream completed normally
                    break
                
                if isinstance(item, Exception):
                    # Error occurred in async task, re-raise it
                    logger.error("Reraising exception from async thread")
                    raise item
                
                # Yield the token batch
                yield item
                
            except queue.Empty:
                # Timeout - vLLM might be hung
                logger.error("Timeout waiting for vLLM tokens (30s)")
                try:
                    future.cancel()  # Try to cancel the background task
                except Exception as cancel_error:
                    logger.warning(f"Error canceling future: {cancel_error}")
                raise TimeoutError("vLLM generation timed out after 30 seconds")
    finally:
        # Ensure the future completes (or is cancelled)
        try:
            future.result(timeout=1.0)
        except Exception:
            pass  # Future may have already completed or been cancelled


def generate_speech_streaming_simple(text: str, speaker: str) -> Generator[np.ndarray, None, None]:
    logger.info(f"generate_speech_streaming_simple: text: {text}, speaker: {speaker}")
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'. Available: {list(SPEAKERS.keys())}")
    
    llm, tokenizer, snac_model, _, _ = get_models()
    
    input_tokens = _build_prompt_tokens(text, speaker, tokenizer)
    
    DECODE_WINDOWS = 6  # Decode 6 windows (42 tokens ≈ 0.51s audio)
    DECODE_THRESHOLD = TOKENS_PER_STEP * DECODE_WINDOWS
    
    token_queue: queue.Queue = queue.Queue(maxsize=10)
    audio_queue: queue.Queue = queue.Queue()
    generation_done = threading.Event()
    decoder_done = threading.Event()
    decoder_error: Optional[Exception] = None
    
    snac_buffer: List[int] = []
    chunk_count = 0
    total_tokens = 0
    
    using_vllm = is_using_vllm()
    logger.info(f"Starting streaming TTS | Speaker: '{speaker}' | vLLM: {using_vllm} | Text: {len(text)} chars")
    
    if not using_vllm:
        raise RuntimeError("vLLM is required for streaming TTS. HuggingFace fallback is not available.")
    
    logger.info("✅ Using vLLM AsyncLLM for true token-by-token streaming")
    
    start_time = time.time()
    
    def decoder_worker():
        nonlocal decoder_error
        decoder_chunk_count = 0
        logger.info("🔧 Decoder thread started")
        
        try:
            while True:
                if generation_done.is_set() and token_queue.empty():
                    logger.info(f"🔧 Decoder thread: generation done and queue empty, exiting")
                    break
                
                try:
                    chunk_tokens = token_queue.get(timeout=0.1)
                    if chunk_tokens is None:
                        logger.info("🔧 Decoder thread: received None sentinel, exiting")
                        break
                    
                    decoder_chunk_count += 1
                    token_count = len(chunk_tokens)
                    decode_start = time.time()
                    
                    try:
                        audio_chunk = _decode_snac_tokens(chunk_tokens, snac_model)
                        decode_end = time.time()
                        decode_duration = decode_end - decode_start
                        logger.info(f"Time taken to decode {token_count} tokens: {decode_duration} seconds")
                        
                        if audio_chunk is not None and len(audio_chunk) > 0:
                            audio_queue.put(audio_chunk)
                        else:
                            logger.warning(f"🔧 Decoder thread: Chunk {decoder_chunk_count} produced empty audio")
                    except Exception as e:
                        logger.error(f"🔧 Decoder thread: Failed to decode chunk {decoder_chunk_count}: {e}", exc_info=True)
                        decoder_error = e
                    
                    token_queue.task_done()
                except queue.Empty:
                    continue
        except Exception as e:
            logger.error(f"🔧 Decoder thread: Fatal error: {e}", exc_info=True)
            decoder_error = e
        finally:
            logger.info(f"🔧 Decoder thread: Finished after processing {decoder_chunk_count} chunks")
            decoder_done.set()
    
    decoder_thread = threading.Thread(target=decoder_worker, daemon=True)
    decoder_thread.start()
    
    try:
        logger.info("Using vLLM for streaming generation")
        
        for new_tokens in _generate_tokens_vllm_streaming(llm, input_tokens):
            total_tokens += len(new_tokens)
            
            new_snac = _extract_snac_tokens(new_tokens)
            snac_buffer.extend(new_snac)
            
            while len(snac_buffer) >= DECODE_THRESHOLD:
                chunk_tokens = snac_buffer[:DECODE_THRESHOLD]
                snac_buffer = snac_buffer[DECODE_THRESHOLD:]
                
                try:
                    token_queue.put(chunk_tokens, block=False)
                except queue.Full:
                    logger.warning(f"📤 Generation thread: Token queue full, blocking...")
                    token_queue.put(chunk_tokens, block=True)
            
            while True:
                try:
                    audio_chunk = audio_queue.get_nowait()
                    chunk_count += 1
                    logger.info(f"🎵 Generation thread: Yielding audio chunk {chunk_count} ({len(audio_chunk)} samples, {len(audio_chunk)/SAMPLE_RATE:.3f}s)")
                    yield audio_chunk
                except queue.Empty:
                    break
        
        if len(snac_buffer) >= TOKENS_PER_STEP:
            usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
            token_queue.put(snac_buffer[:usable])
        
        generation_done.set()
        logger.info("📤 Generation thread: Generation complete, waiting for decoder to finish...")
        
        token_queue.join()
        
        while not audio_queue.empty() or not decoder_done.is_set():
            try:
                audio_chunk = audio_queue.get(timeout=0.1)
                chunk_count += 1
                logger.info(f"🎵 Generation thread: Yielding final audio chunk {chunk_count} ({len(audio_chunk)} samples)")
                yield audio_chunk
            except queue.Empty:
                if decoder_done.is_set() and token_queue.empty():
                    logger.info("📤 Generation thread: Decoder done and queue empty, finished")
                    break
                continue
        
        if decoder_error:
            raise decoder_error
        
        decoder_thread.join(timeout=5.0)
        
    except Exception as e:
        logger.error(f"Generation error: {e}")
        generation_done.set()
        raise
    finally:
        generation_done.set()
        if decoder_thread.is_alive():
            decoder_thread.join(timeout=2.0)
    
    total_time = time.time() - start_time
    logger.info(f"Streaming complete: {chunk_count} chunks, {total_time:.2f}s")


async def generate_speech_streaming_async(text: str, speaker: str) -> AsyncGenerator[np.ndarray, None]:
    """Async version of speech streaming that runs directly on the event loop.
    
    This version is designed for FastAPI/Uvicorn where we need true async streaming.
    It runs vLLM generation directly on the current event loop without cross-thread
    communication issues.
    
    Args:
        text: Text to synthesize
        speaker: Speaker ID
        
    Yields:
        Audio chunks as numpy arrays
    """
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    import uuid
    
    logger.info(f"generate_speech_streaming_async: text: {text}, speaker: {speaker}")
    
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'. Available: {list(SPEAKERS.keys())}")
    
    llm, tokenizer, snac_model, _, _ = get_models()
    
    if not is_using_vllm():
        raise RuntimeError("vLLM is required for async streaming TTS.")
    
    input_tokens = _build_prompt_tokens(text, speaker, tokenizer)
    
    DECODE_WINDOWS = 6  # Decode 6 windows (42 tokens ≈ 0.51s audio)
    DECODE_THRESHOLD = TOKENS_PER_STEP * DECODE_WINDOWS
    
    snac_buffer: List[int] = []
    chunk_count = 0
    
    sampling_params = SamplingParams(
        max_tokens=2000,
        temperature=0,
        top_k=4,
        top_p=0.9,
        repetition_penalty=1.1,
        stop_token_ids=[END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN],
        output_kind=RequestOutputKind.DELTA,
    )
    
    request_id = f"tts-{uuid.uuid4().hex[:8]}"
    prompt_input = {"prompt_token_ids": input_tokens}
    
    logger.info(f"Starting async streaming TTS | Speaker: '{speaker}' | Text: {len(text)} chars")
    start_time = time.time()
    
    try:
        # Use vLLM's async generator directly
        async for output in llm.generate(
            prompt=prompt_input,
            sampling_params=sampling_params,
            request_id=request_id,
        ):
            if output.outputs:
                completion = output.outputs[0]
                new_tokens = list(completion.token_ids)
                
                if new_tokens:
                    # Extract SNAC tokens
                    new_snac = _extract_snac_tokens(new_tokens)
                    snac_buffer.extend(new_snac)
                    
                    # Decode when we have enough tokens
                    while len(snac_buffer) >= DECODE_THRESHOLD:
                        chunk_tokens = snac_buffer[:DECODE_THRESHOLD]
                        snac_buffer = snac_buffer[DECODE_THRESHOLD:]
                        
                        try:
                            audio_chunk = _decode_snac_tokens(chunk_tokens, snac_model)
                            if audio_chunk is not None and len(audio_chunk) > 0:
                                chunk_count += 1
                                logger.info(f"🎵 Yielding audio chunk {chunk_count} ({len(audio_chunk)} samples)")
                                yield audio_chunk
                        except Exception as e:
                            logger.error(f"Failed to decode chunk: {e}")
            
            if output.finished:
                break
        
        # Process remaining tokens
        if len(snac_buffer) >= TOKENS_PER_STEP:
            usable = (len(snac_buffer) // TOKENS_PER_STEP) * TOKENS_PER_STEP
            try:
                audio_chunk = _decode_snac_tokens(snac_buffer[:usable], snac_model)
                if audio_chunk is not None and len(audio_chunk) > 0:
                    chunk_count += 1
                    logger.info(f"🎵 Yielding final audio chunk {chunk_count} ({len(audio_chunk)} samples)")
                    yield audio_chunk
            except Exception as e:
                logger.error(f"Failed to decode final chunk: {e}")
        
        total_time = time.time() - start_time
        logger.info(f"✅ Async streaming complete: {chunk_count} chunks, {total_time:.2f}s")
        
    except Exception as e:
        logger.error(f"Async streaming error: {e}", exc_info=True)
        raise
