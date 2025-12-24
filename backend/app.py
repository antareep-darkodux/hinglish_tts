"""Flask application entry point."""

import atexit
import logging
import os
import signal
import sys
import time

from flask import Flask

from ml.model_loader import load_models, cleanup_models
from api.routes import register_routes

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

# Create Flask app with correct template and static folders
# Templates are in frontend/templates, static files in frontend/static
app = Flask(
    __name__,
    template_folder=os.path.join(os.path.dirname(__file__), "..", "frontend", "templates"),
    static_folder=os.path.join(os.path.dirname(__file__), "..", "frontend", "static"),
    static_url_path="/static"
)

# Load ML models before starting the server
logger.info("Initializing ML models...")
try:
    load_models()
    logger.info("✅ ML models initialized")
except Exception as e:
    logger.error(f"Failed to load models: {e}")
    raise

# Register all routes
register_routes(app)
logger.info("✅ Routes registered")


# Register cleanup handlers to properly release GPU memory on shutdown
def shutdown_handler(signum=None, frame=None):
    """Handle shutdown signals to clean up models."""
    logger.info("Shutdown signal received, cleaning up...")
    cleanup_models()
    if signum is not None:
        sys.exit(0)


# Register for normal exit
atexit.register(cleanup_models)

# Register for signals (SIGINT = Ctrl+C, SIGTERM = kill)
signal.signal(signal.SIGINT, shutdown_handler)
signal.signal(signal.SIGTERM, shutdown_handler)


if __name__ == "__main__":
    # IMPORTANT: Flask reloader is DISABLED because it's incompatible with vLLM
    # 
    # Why? vLLM spawns worker subprocesses that hold GPU memory. When Flask's
    # reloader restarts the app, it creates new processes while old vLLM workers
    # are still running, causing "CUDA out of memory" errors.
    # 
    # For code changes to take effect, you must manually restart the server.
    # 
    # For production, use a WSGI server like gunicorn:
    #   gunicorn -w 1 -b 0.0.0.0:8002 app:app
    app.run(host="0.0.0.0", port=8002, debug=False, use_reloader=False)