"""Flask application entry point."""

import logging
import os

from flask import Flask

from ml.model_loader import load_models
from api.routes import register_routes

# Set PyTorch memory allocation settings
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create Flask app
app = Flask(__name__)

# Load ML models before starting the server
logger.info("Initializing ML models...")
load_models()
logger.info("✅ ML models initialized")

# Register all routes
register_routes(app)
logger.info("✅ Routes registered")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8002, debug=True)