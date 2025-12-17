"""ML model package for TTS generation."""

from ml.model_loader import load_models, get_models
from ml.speech_generator import generate_speech_complete, generate_speech_streaming_simple
from ml.config import SPEAKERS, SAMPLE_RATE

__all__ = [
    "load_models",
    "get_models",
    "generate_speech_complete",
    "generate_speech_streaming_simple",
    "SPEAKERS",
    "SAMPLE_RATE",
]

