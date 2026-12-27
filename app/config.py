"""All settings come from environment variables (see .env.example)."""
import os
from pathlib import Path

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
FRAME_DIR = DATA_DIR / "frames"
DB_PATH = DATA_DIR / "platform.db"

REDIS_URL = os.getenv("REDIS_URL", "")          # empty -> in-process thread pool (dev mode)
MOCK_MODELS = os.getenv("MOCK_MODELS", "0") == "1"  # fake ASR/LLM/embeddings: runs with no GPU/keys

# --- LLM providers (OpenAI-compatible APIs). Vision needs Gemini; text can be Groq or Gemini. ---
KEYS = {"gemini": os.getenv("GEMINI_API_KEY", ""), "groq": os.getenv("GROQ_API_KEY", "")}
TEXT_PROVIDER = os.getenv("TEXT_PROVIDER") or ("groq" if KEYS["groq"] else "gemini" if KEYS["gemini"] else "")
VISION_PROVIDER = os.getenv("VISION_PROVIDER") or ("gemini" if KEYS["gemini"] else "")
DEFAULT_MODELS = {"groq": "openai/gpt-oss-120b", "gemini": "gemini-3.1-flash-lite"}
TEXT_MODEL = os.getenv("TEXT_MODEL") or DEFAULT_MODELS.get(TEXT_PROVIDER, "")      # summaries + Q&A
VISION_MODEL = os.getenv("VISION_MODEL") or DEFAULT_MODELS.get(VISION_PROVIDER, "")  # frame captions

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "base")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DIARIZE_THRESHOLD = float(os.getenv("DIARIZE_THRESHOLD", "0.3"))  # cosine distance for merging speakers

ACCESS_PASSWORD = os.getenv("ACCESS_PASSWORD", "")  # set on public deploys: enables HTTP Basic auth

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))
MAX_SCENES = int(os.getenv("MAX_SCENES", "40"))        # caps vision calls (= cost) per video
MIN_SCENE_SEC = float(os.getenv("MIN_SCENE_SEC", "2"))
MAX_SCENE_SEC = float(os.getenv("MAX_SCENE_SEC", "60"))  # long static scenes get split

VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp"}

def mock_text() -> bool:
    return MOCK_MODELS or not KEYS.get(TEXT_PROVIDER)

def mock_vision() -> bool:
    return MOCK_MODELS or not KEYS.get(VISION_PROVIDER)

for d in (UPLOAD_DIR, FRAME_DIR):
    d.mkdir(parents=True, exist_ok=True)
