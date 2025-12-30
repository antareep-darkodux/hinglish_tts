"""FastAPI application entry point."""

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ml.model_loader import load_models, cleanup_models
from api.routes import router, set_templates

# Set PyTorch memory allocation settings
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

# Set vLLM multiprocessing method (required when CUDA is initialized)
# This must be set before importing vLLM
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

# Configure logging to both console and file
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"app_{time.strftime('%Y%m%d_%H%M%S')}.log")

# Create formatters
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

# File handler - writes to file
file_handler = logging.FileHandler(log_file, encoding='utf-8')
file_handler.setLevel(logging.DEBUG)  # Log everything to file
file_handler.setFormatter(formatter)

# Console handler - writes to terminal
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)  # Only INFO and above to console
console_handler.setFormatter(formatter)

# Configure root logger
root_logger = logging.getLogger()
root_logger.setLevel(logging.DEBUG)
root_logger.addHandler(file_handler)
root_logger.addHandler(console_handler)

logger = logging.getLogger(__name__)
logger.info(f"📝 Logging to file: {log_file}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    # Startup: Load ML models
    logger.info("Initializing ML models...")
    try:
        load_models()
        logger.info("✅ ML models initialized")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise
    
    yield  # App is running
    
    # Shutdown: Cleanup models
    logger.info("Shutdown signal received, cleaning up...")
    cleanup_models()


# Create FastAPI app
app = FastAPI(
    title="Hinglish TTS",
    description="Text-to-Speech API for Hinglish",
    lifespan=lifespan,
)

# Set up templates
templates_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "templates")
templates = Jinja2Templates(directory=templates_path)
set_templates(templates)

# Mount static files
static_path = os.path.join(os.path.dirname(__file__), "..", "frontend", "static")
app.mount("/static", StaticFiles(directory=static_path), name="static")

# Include routes
app.include_router(router)
logger.info("✅ Routes registered")


if __name__ == "__main__":
    import uvicorn
    
    # IMPORTANT: Uvicorn reloader is DISABLED because it's incompatible with vLLM
    # 
    # Why? vLLM spawns worker subprocesses that hold GPU memory. When the
    # reloader restarts the app, it creates new processes while old vLLM workers
    # are still running, causing "CUDA out of memory" errors.
    # 
    # For code changes to take effect, you must manually restart the server.
    # 
    # For production, run with:
    #   uvicorn app:app --host 0.0.0.0 --port 8002 --workers 1
    uvicorn.run(app, host="0.0.0.0", port=8002, reload=False)
