"""Model loading and initialization."""

import logging
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from snac import SNAC

from ml.config import MODEL_ID, SNAC_ID

logger = logging.getLogger(__name__)

# Global model instances
_model = None
_tokenizer = None
_snac_model = None
_device = None
_pad_token_id = None


def load_models():
    """Load and initialize all ML models."""
    global _model, _tokenizer, _snac_model, _device, _pad_token_id
    
    if _model is not None:
        logger.info("Models already loaded, skipping reload")
        return
    
    logger.info("Loading Veena model from %s", MODEL_ID)
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Check if MODEL_ID is a local path with PEFT adapter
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
            _model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
                max_memory={0: "20GB"},
                trust_remote_code=True,
            )
            logger.info(f"Loading PEFT adapter from: {adapter_path}")
            _model = PeftModel.from_pretrained(_model, adapter_path)
            # Merge adapter weights for faster inference (reduces overhead during generation)
            logger.info("Merging PEFT adapter weights for faster inference...")
            _model = _model.merge_and_unload()
            logger.info("✅ PEFT adapter merged successfully")
        else:
            # Load regular model
            logger.info("Loading model with memory-efficient settings...")
            _model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype=torch.float16,
                device_map="auto",  # Let transformers handle device mapping automatically
                low_cpu_mem_usage=True,  # Use memory-efficient loading
                max_memory={0: "20GB"},  # Limit to 20GB to leave room for other processes
                trust_remote_code=True,
            )
        
        # Verify model is on GPU
        model_device = next(_model.parameters()).device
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
            _model = AutoModelForCausalLM.from_pretrained(
                base_model_id,
                torch_dtype=torch_dtype,
                device_map=None,
                trust_remote_code=True,
            )
            logger.info(f"Loading PEFT adapter from: {adapter_path}")
            _model = PeftModel.from_pretrained(_model, adapter_path)
            # Merge adapter weights for faster inference (reduces overhead during generation)
            logger.info("Merging PEFT adapter weights for faster inference...")
            _model = _model.merge_and_unload()
            logger.info("✅ PEFT adapter merged successfully")
        else:
            _model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                torch_dtype=torch_dtype,
                device_map=None,
                trust_remote_code=True,
            )

    if not torch.cuda.is_available():
        _model = _model.to(_device)
    
    # Set to eval mode for inference
    _model.eval()
    
    # Set reasonable memory fraction to leave room for inference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        # Set memory fraction to 80% to leave room for KV cache and activations
        torch.cuda.memory.set_per_process_memory_fraction(0.80, device=0)
        logger.info("✅ Set GPU memory fraction to 80% for stable inference")
    
    # Load tokenizer from adapter path if it exists, otherwise from MODEL_ID
    tokenizer_path = adapter_path if adapter_path else MODEL_ID
    _tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    _pad_token_id = _tokenizer.pad_token_id or _tokenizer.eos_token_id

    logger.info("Loading SNAC decoder from %s", SNAC_ID)
    _snac_model = SNAC.from_pretrained(SNAC_ID).eval()
    if torch.cuda.is_available():
        _snac_model = _snac_model.cuda()
    
    logger.info("✅ All models loaded successfully")


def get_models():
    """Get loaded model instances."""
    if _model is None:
        raise RuntimeError("Models not loaded. Call load_models() first.")
    return _model, _tokenizer, _snac_model, _device, _pad_token_id

