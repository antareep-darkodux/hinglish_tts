"""Speech generation functions for TTS with vLLM and HuggingFace support."""

import asyncio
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
from ml.model_loader import get_models, is_using_vllm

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


def _generate_tokens_vllm_streaming(
    llm,
    prompt_tokens: List[int],
    max_tokens: int = 2000,
) -> Generator[List[int], None, None]:
    """Generate tokens using vLLM AsyncLLM with TRUE streaming.
    
    Uses AsyncLLM's DELTA mode to stream tokens as they're generated,
    enabling real-time parallel decoding.
    
    Args:
        llm: vLLM AsyncLLM instance
        prompt_tokens: Input prompt token IDs
        max_tokens: Maximum tokens to generate
        
    Yields:
        Batches of newly generated token IDs (as they're generated)
    """
    import asyncio
    import uuid
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    
    try:
        from vllm.v1.engine.async_llm import AsyncLLM
        is_async_llm = isinstance(llm, AsyncLLM)
    except ImportError:
        is_async_llm = False
    
    if not is_async_llm:
        logger.warning("LLM is not AsyncLLM, falling back to batch generation")
        from vllm import SamplingParams
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=0.0,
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
    
    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        stop_token_ids=[END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN],
        output_kind=RequestOutputKind.CUMULATIVE,
    )
    
    request_id = f"tts-{uuid.uuid4().hex[:8]}"
    
    async def async_stream():
        """Async generator that streams tokens."""
        last_token_count = 0
        output_count = 0
        gen_start_time = None
        
        try:
            prompt_input = {"prompt_token_ids": prompt_tokens}
            
            vllm_gen = None
            generator_exhausted = False
            try:
                gen_start_time = time.time()
                vllm_gen = llm.generate(
                    prompt=prompt_input,
                    sampling_params=sampling_params,
                    request_id=request_id,
                )
                
                async for output in vllm_gen:
                    if output.outputs:
                        completion = output.outputs[0]
                        all_tokens = list(completion.token_ids)
                        current_count = len(all_tokens)
                        output_count += 1
                        
                        if current_count > last_token_count:
                            new_tokens = all_tokens[last_token_count:]
                            token_count = len(new_tokens)
                            gen_end_time = time.time()
                            
                            if gen_start_time is not None:
                                gen_duration = gen_end_time - gen_start_time
                                logger.info(f"Time taken to generate {token_count} tokens: {gen_duration} seconds")
                            
                            last_token_count = current_count
                            gen_start_time = time.time()  # Start timing for next batch
                            
                            yield new_tokens
                    
                    if output.finished:
                        generator_exhausted = True
                        break
            except Exception as e:
                if vllm_gen is not None and not generator_exhausted:
                    try:
                        logger.debug("Closing vLLM generator due to error")
                        await vllm_gen.aclose()
                    except Exception as close_error:
                        logger.warning(f"Error closing vLLM generator after exception: {close_error}")
                raise
        except Exception as e:
            logger.error(f"Error in async streaming: {e}", exc_info=True)
            error_type = type(e).__name__
            error_msg = str(e).lower()
            if "enginedead" in error_type.lower() or "engine" in error_msg and "dead" in error_msg:
                logger.error("⚠️ vLLM engine appears to be dead. This may require restarting the server.")
                logger.error("This can happen if the engine crashed during a previous request.")
            raise
    
    logger.info("Using thread-based async bridge for vLLM streaming")
    
    result_queue = queue.Queue()
    exception_queue = queue.Queue()
    done_event = threading.Event()
    
    def run_async_in_thread():
        """Run async generator in a new event loop in this thread."""
        new_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(new_loop)
        async_gen = None
        try:
            async_gen = async_stream()
            async def consume():
                try:
                    async for item in async_gen:
                        result_queue.put(item)
                    result_queue.put(None) 
                except Exception as e:
                    logger.error(f"Error in async consumption: {e}", exc_info=True)
                    if async_gen is not None:
                        try:
                            await async_gen.aclose()
                            logger.debug("Async generator closed after error")
                        except Exception as close_error:
                            logger.warning(f"Error closing async generator after exception: {close_error}")
                    exception_queue.put(e)
                    result_queue.put(None)
            
            try:
                new_loop.run_until_complete(consume())
            except Exception as e:
                logger.error(f"Error in async thread: {e}", exc_info=True)
                if async_gen is not None:
                    try:
                        if new_loop.is_running():
                            asyncio.run_coroutine_threadsafe(async_gen.aclose(), new_loop)
                        else:
                            try:
                                new_loop.run_until_complete(async_gen.aclose())
                            except Exception:
                                pass
                    except Exception as close_error:
                        logger.warning(f"Error closing async generator in exception handler: {close_error}")
                exception_queue.put(e)
                result_queue.put(None)
        finally:
            
            try:
                pending = [t for t in asyncio.all_tasks(new_loop) if not t.done()]
                for task in pending:
                    task.cancel()
                if pending:
                    new_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            except Exception as e:
                logger.warning(f"Error canceling pending tasks: {e}")
            
            try:
                new_loop.close()
            except Exception as e:
                logger.warning(f"Error closing event loop: {e}")
            
            done_event.set()
    
    thread = threading.Thread(target=run_async_in_thread, daemon=True)
    thread.start()
    
    try:
        while True:
            try:
                batch = result_queue.get(timeout=2.0)
                if batch is None:
                    break
                yield batch
            except queue.Empty:
                if done_event.is_set():
                    break
                if not exception_queue.empty():
                    raise exception_queue.get()
                continue
    finally:
        thread.join(timeout=10.0)
        if thread.is_alive():
            logger.warning("Async thread did not finish within timeout")
        
        if not exception_queue.empty():
            raise exception_queue.get()


def _generate_tokens_vllm(
    llm,
    prompt_tokens: List[int],
    max_tokens: int = 2000,
) -> List[int]:
    """Generate all tokens using vLLM (non-streaming, for complete generation).
    
    Args:
        llm: vLLM LLM instance
        prompt_tokens: Input prompt token IDs
        max_tokens: Maximum tokens to generate
        
    Returns:
        List of all generated token IDs
    """
    all_tokens = []
    for batch in _generate_tokens_vllm_streaming(llm, prompt_tokens, max_tokens):
        all_tokens.extend(batch)
    return all_tokens


def _generate_tokens_hf_streaming(
    model,
    tokenizer,
    prompt_tokens: List[int],
    device: torch.device,
    pad_token_id: int,
    batch_size: int = 42,
    max_tokens: int = 2000,
) -> Generator[List[int], None, None]:
    """Generate tokens using HuggingFace in streaming batches.
    
    Args:
        model: HuggingFace model
        tokenizer: Tokenizer
        prompt_tokens: Input prompt token IDs
        device: Device to run on
        pad_token_id: Pad token ID
        batch_size: Tokens to generate per batch
        max_tokens: Maximum total tokens
        
    Yields:
        Batches of generated token IDs
    """
    current_ids = torch.tensor([prompt_tokens], device=device, dtype=torch.long)
    total_tokens = 0
    
    with torch.inference_mode():
        while total_tokens < max_tokens:
            gen_start = time.time()
            output = model.generate(
                current_ids,
                max_new_tokens=batch_size,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_token_id,
                eos_token_id=END_OF_SPEECH_TOKEN,
            )
            gen_end = time.time()
            
            if isinstance(output, torch.Tensor):
                output_tensor = output
            elif isinstance(output, (tuple, list)) and len(output) > 0:
                output_tensor = output[0]
            else:
                raise ValueError(f"Unexpected output type: {type(output)}")
            
            new_tokens = output_tensor[0, current_ids.shape[1]:].tolist()
            
            if not new_tokens:
                break
            
            token_count = len(new_tokens)
            total_tokens += token_count
            gen_duration = gen_end - gen_start
            logger.info(f"Time taken to generate {token_count} tokens: {gen_duration} seconds")
            
            eos_found = False
            for i, tid in enumerate(new_tokens):
                if tid in [END_OF_SPEECH_TOKEN, END_OF_AI_TOKEN]:
                    new_tokens = new_tokens[:i]
                    eos_found = True
                    break
            
            if new_tokens:
                yield new_tokens
            
            if eos_found:
                break
            
            current_ids = output_tensor


def generate_speech_streaming_simple(text: str, speaker: str) -> Generator[np.ndarray, None, None]:
    """Stream audio chunks with low latency using parallel generation and decoding.
    
    Uses vLLM if available for faster inference, with parallel SNAC decoding.
    Falls back to HuggingFace with streaming generation.
    
    Args:
        text: Input text to synthesize
        speaker: Speaker ID (must be in SPEAKERS)
        
    Yields:
        np.ndarray: Audio chunks (float32, mono, SAMPLE_RATE Hz)
    """

    logger.info(f"generate_speech_streaming_simple: text: {text}, speaker: {speaker}")
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'. Available: {list(SPEAKERS.keys())}")
    
    llm, tokenizer, snac_model, device, pad_token_id = get_models()
    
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
    
    if using_vllm:
        logger.info("✅ Using vLLM AsyncLLM for true token-by-token streaming")
    
    start_time = time.time()
    
    def decoder_worker():
        """Worker thread that continuously decodes tokens from the queue."""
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
        if using_vllm:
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
            
        else:
            logger.info("Using HuggingFace for generation")
            BATCH_SIZE = 42
            
            for new_tokens in _generate_tokens_hf_streaming(
                llm, tokenizer, input_tokens, device, pad_token_id, BATCH_SIZE
            ):
                total_tokens += len(new_tokens)
                
                snac_tokens = _extract_snac_tokens(new_tokens)
                
                if not snac_tokens and new_tokens:
                    non_snac = [t for t in new_tokens if not (AUDIO_CODE_BASE_OFFSET <= t < AUDIO_CODE_BASE_OFFSET + TOKENS_PER_STEP * CODEBOOK_SIZE)]
                    logger.warning(f"No SNAC tokens in batch! Sample: {non_snac[:10]}")
                
                snac_buffer.extend(snac_tokens)
                
                while len(snac_buffer) >= DECODE_THRESHOLD:
                    chunk_tokens = snac_buffer[:DECODE_THRESHOLD]
                    snac_buffer = snac_buffer[DECODE_THRESHOLD:]
                    
                    try:
                        token_queue.put(chunk_tokens, block=False)
                    except queue.Full:
                        logger.warning(f"📤 Generation thread (HF): Token queue full, blocking...")
                        token_queue.put(chunk_tokens, block=True)
                
                while True:
                    try:
                        audio_chunk = audio_queue.get_nowait()
                        chunk_count += 1
                        logger.info(f"🎵 Generation thread (HF): Yielding audio chunk {chunk_count} ({len(audio_chunk)} samples)")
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


def generate_speech_complete(text: str, speaker: str) -> np.ndarray:
    """Generate complete audio at once (non-streaming).
    
    Uses vLLM if available for faster inference.
    
    Args:
        text: Input text to synthesize
        speaker: Speaker ID (must be in SPEAKERS)
        
    Returns:
        Complete audio as float32 numpy array
    """
    if speaker not in SPEAKERS:
        raise ValueError(f"Unsupported speaker '{speaker}'.")
    
    llm, tokenizer, snac_model, device, pad_token_id = get_models()
    
    # Build input prompt
    input_tokens = _build_prompt_tokens(text, speaker, tokenizer)
    
    using_vllm = is_using_vllm()
    logger.info(f"Starting complete TTS | Speaker: '{speaker}' | vLLM: {using_vllm} | Text: {len(text)} chars")
    start_time = time.time()
    
    if using_vllm:
        generated_tokens = _generate_tokens_vllm(llm, input_tokens)
    else:
        input_ids = torch.tensor([input_tokens], device=device, dtype=torch.long)
        
        with torch.inference_mode():
            output = llm.generate(
                input_ids,
                max_new_tokens=2000,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_token_id,
                eos_token_id=END_OF_SPEECH_TOKEN,
            )
            
            if isinstance(output, torch.Tensor):
                output_tensor = output
            elif isinstance(output, (tuple, list)) and len(output) > 0:
                output_tensor = output[0]
            else:
                raise ValueError(f"Unexpected output type: {type(output)}")
            
            generated_tokens = output_tensor[0, input_ids.shape[1]:].tolist()
    
    snac_tokens = _extract_snac_tokens(generated_tokens)
    
    if not snac_tokens:
        raise ValueError("No SNAC tokens generated")
    
    
    audio = _decode_snac_tokens(snac_tokens, snac_model)
    
    total_time = time.time() - start_time
    audio_duration = len(audio) / SAMPLE_RATE
    logger.info(f"Complete TTS done: {audio_duration:.2f}s audio in {total_time:.2f}s")
    
    return audio
