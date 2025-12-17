"""Configuration constants for ML models."""

from typing import Dict

MODEL_ID = "maya-research/Veena"
# MODEL_ID = "hinglish_finetuned_tts"
SNAC_ID = "hubertsiuzdak/snac_24khz"
SAMPLE_RATE = 24_000

SPEAKERS: Dict[str, str] = {
    "kavya": "Kavya (Female)",
    "agastya": "Agastya (Male)",
    "maitri": "Maitri (Female)",
    "vinaya": "Vinaya (Male)",
}

# Token constants
START_OF_SPEECH_TOKEN = 128257
END_OF_SPEECH_TOKEN = 128258
START_OF_HUMAN_TOKEN = 128259
END_OF_HUMAN_TOKEN = 128260
START_OF_AI_TOKEN = 128261
END_OF_AI_TOKEN = 128262
AUDIO_CODE_BASE_OFFSET = 128266
TOKENS_PER_STEP = 7
CODEBOOK_SIZE = 4096
HIERARCHY_LEVELS = 3

