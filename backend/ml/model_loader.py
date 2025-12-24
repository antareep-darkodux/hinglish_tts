"""Model loading and initialization with vLLM support."""

import logging
import os
from typing import Optional, Tuple, Any

import torch
from transformers import AutoTokenizer
from snac import SNAC

from ml.config import MODEL_ID, SNAC_ID, END_OF_SPEECH_TOKEN

logger = logging.getLogger(__name__)

# Global model instances
_llm = None  # vLLM LLM instance or HuggingFace model
_tokenizer = None
_snac_model = None
_device = None
_pad_token_id = None
_use_vllm = False  # Flag to track if vLLM is being used


def _check_vllm_available() -> bool:
    """Check if vLLM is available and can be imported."""
    try:
        from vllm import LLM, SamplingParams
        return True
    except ImportError:
        return False


def _load_vllm_model(model_id: str, adapter_path: Optional[str] = None):
    """Load model using vLLM AsyncLLM for streaming inference.
    
    Args:
        model_id: HuggingFace model ID or local path
        adapter_path: Optional path to PEFT adapter (will need pre-merge)
        
    Returns:
        vLLM AsyncLLM instance (supports true streaming)
    """
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM
    import os
    
    # Set multiprocessing start method for vLLM compatibility
    # vLLM requires 'spawn' method when CUDA is initialized
    import multiprocessing as mp
    try:
        if mp.get_start_method(allow_none=True) != 'spawn':
            mp.set_start_method('spawn', force=True)
            logger.info("Set multiprocessing start method to 'spawn' for vLLM")
    except RuntimeError:
        # Already set, ignore
        pass
    
    # Get GPU memory info and check available memory
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        gpu_name = torch.cuda.get_device_name(0)
        logger.info(f"GPU: {gpu_name}")
        logger.info(f"GPU Memory: {gpu_memory:.2f} GB")
        
        # Check current memory usage
        torch.cuda.empty_cache()  # Clear any cached allocations
        allocated = torch.cuda.memory_allocated(0) / 1e9
        reserved = torch.cuda.memory_reserved(0) / 1e9
        free_memory = gpu_memory - reserved
        
        logger.info(f"Current GPU usage: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
        logger.info(f"Free GPU memory: {free_memory:.2f} GB")
        
        # Calculate safe GPU memory utilization
        # Leave at least 4GB for SNAC decoder and overhead
        # Use 70% of free memory or 0.6 total, whichever is smaller
        target_memory = min(free_memory - 4, gpu_memory * 0.6)
        if target_memory < 8:
            # Not enough memory, use conservative setting
            gpu_memory_utilization = 0.5
            logger.warning(f"Low free memory ({free_memory:.2f} GB), using conservative GPU utilization: {gpu_memory_utilization}")
        else:
            gpu_memory_utilization = min(0.75, target_memory / gpu_memory)
            logger.info(f"Setting GPU memory utilization to {gpu_memory_utilization:.2%}")
    else:
        gpu_memory_utilization = 0.75
    
    # For PEFT adapters, we need to merge them first
    # vLLM has LoRA support but requires specific format
    if adapter_path:
        logger.warning("PEFT adapter detected. For vLLM, adapters need to be pre-merged.")
        logger.warning("Attempting to merge adapter and save to temp location...")
        
        # Merge adapter weights using HuggingFace first
        merged_path = _merge_peft_adapter(model_id, adapter_path)
        model_to_load = merged_path
    else:
        model_to_load = model_id
    
    logger.info(f"Loading model with vLLM AsyncLLM (streaming): {model_to_load}")
    
    # Initialize AsyncLLM for true streaming support
    engine_args = AsyncEngineArgs(
        model=model_to_load,
        dtype="float16",
        trust_remote_code=True,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=4096,  # Reasonable context length for TTS
        enforce_eager=False,  # Allow CUDA graphs for better performance
    )
    
    llm = AsyncLLM.from_engine_args(engine_args)
    
    # CRITICAL: Start the persistent background event loop for vLLM
    # This must be done AFTER AsyncLLM is created and BEFORE any requests
    # vLLM's AsyncLLM requires a single, persistent event loop that lives
    # for the entire application lifetime
    from ml.speech_generator import start_vllm_background_loop
    start_vllm_background_loop()
    
    logger.info("✅ vLLM AsyncLLM model loaded successfully (supports streaming)")
    return llm


def _merge_peft_adapter(base_model_id: str, adapter_path: str) -> str:
    """Merge PEFT adapter into base model and save temporarily.
    
    Args:
        base_model_id: Base model identifier
        adapter_path: Path to PEFT adapter
        
    Returns:
        Path to merged model
    """
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    import tempfile
    
    logger.info(f"Merging PEFT adapter from {adapter_path} into {base_model_id}")
    
    # Load base model
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="cpu",  # Load to CPU for merging
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    
    # Load and merge adapter
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()
    
    # Save merged model to temp directory
    merged_path = os.path.join(tempfile.gettempdir(), "vllm_merged_model")
    os.makedirs(merged_path, exist_ok=True)
    
    logger.info(f"Saving merged model to {merged_path}")
    model.save_pretrained(merged_path)
    
    # Also copy tokenizer
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    tokenizer.save_pretrained(merged_path)
    
    # Clean up base model from memory
    del base_model
    del model
    torch.cuda.empty_cache()
    
    logger.info("✅ PEFT adapter merged successfully")
    return merged_path


def _check_gpu_memory_available() -> bool:
    """Check if there's enough free GPU memory for vLLM.
    
    Returns:
        True if enough memory is available, False otherwise
    """
    if not torch.cuda.is_available():
        return False
    
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
    reserved = torch.cuda.memory_reserved(0) / 1e9
    free_memory = gpu_memory - reserved
    
    # Need at least 8GB free for vLLM model
    if free_memory < 8:
        logger.warning(f"Insufficient GPU memory: {free_memory:.2f} GB free (need ~8GB)")
        logger.warning("This might be due to a previous vLLM process still running.")
        logger.warning("Try restarting the application or killing existing vLLM processes.")
        return False
    
    return True


def load_models():
    """Load and initialize all ML models with vLLM if available."""
    global _llm, _tokenizer, _snac_model, _device, _pad_token_id, _use_vllm
    
    if _llm is not None:
        logger.info("Models already loaded, skipping reload")
        return
    
    logger.info("Loading Veena model from %s", MODEL_ID)
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    adapter_path = None
    base_model_id = "maya-research/Veena"
    
    if os.path.isdir(MODEL_ID) and os.path.exists(os.path.join(MODEL_ID, "adapter_config.json")):
        adapter_path = MODEL_ID
        logger.info(f"Detected PEFT adapter at: {adapter_path}")
    
    disable_vllm = os.environ.get("DISABLE_VLLM", "0") == "1"
    if disable_vllm:
        logger.info("DISABLE_VLLM=1: Using HuggingFace for better streaming latency")
    
    if _check_vllm_available() and torch.cuda.is_available() and not disable_vllm:
        if not _check_gpu_memory_available():
            logger.warning("Not enough GPU memory for vLLM, falling back to HuggingFace")
            _use_vllm = False
            _load_hf_model(adapter_path, base_model_id)
            return
        
        logger.info("🚀 vLLM is available, using optimized inference")
        
        # Clear GPU memory before loading vLLM
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        
        try:
            model_to_use = base_model_id if adapter_path else MODEL_ID
            _llm = _load_vllm_model(model_to_use, adapter_path)
            _use_vllm = True
            
            # Log GPU memory usage
            torch.cuda.empty_cache()
            allocated = torch.cuda.memory_allocated(0) / 1e9
            reserved = torch.cuda.memory_reserved(0) / 1e9
            logger.info(f"GPU Memory after vLLM load: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
            
        except RuntimeError as e:
            error_str = str(e)
            # Check for multiprocessing errors (Flask reloader issue)
            if "bootstrapping phase" in error_str or "freeze_support" in error_str:
                logger.error("vLLM multiprocessing error detected. This often happens with Flask debug mode.")
                logger.error("Solution: Set debug=False in app.py or use a production WSGI server.")
                logger.info("Falling back to HuggingFace transformers")
            # Check for OOM errors
            elif "out of memory" in error_str.lower() or "CUDA out of memory" in error_str:
                logger.error("CUDA out of memory. Previous vLLM process may still be running.")
                logger.error("Solution: Restart the application or kill existing vLLM processes.")
                logger.info("Falling back to HuggingFace transformers")
            else:
                logger.error(f"Failed to load with vLLM: {e}")
                logger.info("Falling back to HuggingFace transformers")
            
            _use_vllm = False
            # Clear any partial vLLM allocations
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _load_hf_model(adapter_path, base_model_id)
        except Exception as e:
            logger.error(f"Failed to load with vLLM: {e}")
            logger.info("Falling back to HuggingFace transformers")
            _use_vllm = False
            # Clear any partial vLLM allocations
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _load_hf_model(adapter_path, base_model_id)
    else:
        if not _check_vllm_available():
            logger.warning("vLLM not available. Install with: pip install vllm")
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, vLLM requires GPU")
        
        logger.info("Using HuggingFace transformers for inference")
        _use_vllm = False
        _load_hf_model(adapter_path, base_model_id)
    
    # Load tokenizer (always from HuggingFace for compatibility)
    tokenizer_path = adapter_path if adapter_path else MODEL_ID
    _tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    _pad_token_id = _tokenizer.pad_token_id or _tokenizer.eos_token_id
    logger.info("✅ Tokenizer loaded")
    
    # Load SNAC decoder
    logger.info("Loading SNAC decoder from %s", SNAC_ID)
    _snac_model = SNAC.from_pretrained(SNAC_ID).eval()
    if torch.cuda.is_available():
        _snac_model = _snac_model.cuda()
    logger.info("✅ SNAC decoder loaded")
    
    logger.info("✅ All models loaded successfully (vLLM: %s)", _use_vllm)


def _load_hf_model(adapter_path: Optional[str], base_model_id: str):
    """Fallback: Load model using HuggingFace transformers."""
    global _llm
    
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.empty_cache()
        
        if adapter_path:
            logger.info(f"Loading base model: {base_model_id}")
            _llm = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
                max_memory={0: "20GB"},
                trust_remote_code=True,
            )
            logger.info(f"Loading PEFT adapter from: {adapter_path}")
            _llm = PeftModel.from_pretrained(_llm, adapter_path)
            _llm = _llm.merge_and_unload()
            logger.info("✅ PEFT adapter merged successfully")
        else:
            logger.info("Loading model with HuggingFace transformers...")
            _llm = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
                max_memory={0: "20GB"},
                trust_remote_code=True,
            )
        
        model_device = next(_llm.parameters()).device
        logger.info(f"✅ HF Model loaded on device: {model_device}")
    else:
        from transformers import AutoModelForCausalLM
        _llm = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float32,
            trust_remote_code=True,
        )
        _llm = _llm.to(_device)
    
    _llm.eval()


def get_models() -> Tuple[Any, Any, Any, torch.device, int]:
    """Get loaded model instances.
    
    Returns:
        Tuple of (llm, tokenizer, snac_model, device, pad_token_id)
    """
    if _llm is None:
        raise RuntimeError("Models not loaded. Call load_models() first.")
    return _llm, _tokenizer, _snac_model, _device, _pad_token_id


def is_using_vllm() -> bool:
    """Check if vLLM is being used for inference."""
    return _use_vllm


def get_vllm_sampling_params(
    max_tokens: int = 2000,
    temperature: float = 0.0,
    stop_token_ids: Optional[list] = None,
):
    """Get vLLM SamplingParams for generation.
    
    Args:
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature (0 for greedy)
        stop_token_ids: List of token IDs to stop generation
        
    Returns:
        vLLM SamplingParams instance
    """
    if not _use_vllm:
        raise RuntimeError("vLLM is not being used")
    
    from vllm import SamplingParams
    
    if stop_token_ids is None:
        stop_token_ids = [END_OF_SPEECH_TOKEN]
    
    return SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        stop_token_ids=stop_token_ids,
    )


def cleanup_models():
    """Clean up models and release GPU memory.
    
    Call this before shutting down the application to properly
    release vLLM worker processes and GPU memory.
    """
    global _llm, _tokenizer, _snac_model, _device, _pad_token_id, _use_vllm
    
    logger.info("Cleaning up models...")
    
    # Clean up vLLM if it's being used
    if _use_vllm and _llm is not None:
        try:
            # vLLM's LLM class should clean up its workers when deleted
            del _llm
            _llm = None
            logger.info("vLLM model cleaned up")
        except Exception as e:
            logger.warning(f"Error cleaning up vLLM: {e}")
    elif _llm is not None:
        try:
            del _llm
            _llm = None
            logger.info("HuggingFace model cleaned up")
        except Exception as e:
            logger.warning(f"Error cleaning up HF model: {e}")
    
    # Clean up SNAC
    if _snac_model is not None:
        try:
            del _snac_model
            _snac_model = None
            logger.info("SNAC model cleaned up")
        except Exception as e:
            logger.warning(f"Error cleaning up SNAC: {e}")
    
    # Clean up tokenizer
    if _tokenizer is not None:
        del _tokenizer
        _tokenizer = None
    
    # Reset flags
    _use_vllm = False
    _pad_token_id = None
    
    # Clear GPU memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.info("GPU memory cleared")
    
    logger.info("✅ Model cleanup complete")
