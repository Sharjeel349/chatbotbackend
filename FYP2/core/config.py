import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BASE_DIR / ".env")

ALLOW_WHISPER_DOWNLOAD = os.getenv("ALLOW_WHISPER_DOWNLOAD", "true").lower() in ("true", "1", "yes")
if not ALLOW_WHISPER_DOWNLOAD:
    os.environ["HF_HUB_OFFLINE"] = "1"

# Set these before loading model, vector search and tracing libraries.
os.environ.update(
    HF_HUB_DISABLE_TELEMETRY="1",
    ANONYMIZED_TELEMETRY="false",
    OTEL_SDK_DISABLED="true",
    LANGCHAIN_TRACING="false",
    LANGCHAIN_TRACING_V2="false",
    LANGSMITH_TRACING="false",
    LANGSMITH_TRACING_V2="false",
    OLLAMA_NO_CLOUD="1",
)

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
DB_HOST = os.getenv("DB_HOST", "localhost")
if DB_HOST not in LOCAL_HOSTS and not (DB_HOST.startswith("/") and "," not in DB_HOST):
    raise ValueError("Offline mode requires a local PostgreSQL host or Unix socket.")

DB_CONFIG = {
    "host": DB_HOST,
    "database": os.getenv("DB_NAME", "fyp_i"),
    "user": os.getenv("DB_USER", ""),
    "password": os.getenv("DB_PASSWORD", ""),
    "port": int(os.getenv("DB_PORT", "5432")),
    "connect_timeout": 5,
    "application_name": "university-ai-advisor",
}


# Shared project locations. Keep the same paths when moving services.
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
CHROMA_DIR = BASE_DIR / "chroma_db"
AUDIO_DIR = BASE_DIR / "static" / "audio"
MODEL_CACHE_DIR = BASE_DIR / "model_cache"
WHISPER_CACHE_DIR = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "whisper"

# Chat and local model settings
MAX_HISTORY_MESSAGES = 3


def local_ollama_address(url: str) -> str:
    """Use only a loopback address, even when a custom Ollama port is configured."""
    parsed = urlsplit(url)
    if parsed.scheme != "http" or parsed.hostname not in LOCAL_HOSTS:
        raise ValueError("Offline mode requires Ollama to run on localhost.")
    host = "[::1]" if parsed.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:{parsed.port or 11434}"


LOCAL_OLLAMA = local_ollama_address(os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate"))
OLLAMA_MODEL_DEFAULT = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_MODEL_ENGLISH = os.getenv("OLLAMA_MODEL_ENGLISH", OLLAMA_MODEL_DEFAULT)
OLLAMA_MODEL_ROMAN_URDU = os.getenv("OLLAMA_MODEL_ROMAN_URDU", OLLAMA_MODEL_DEFAULT)
EMBED_MODEL = "nomic-embed-text"
ADVICE_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")

# Load GPU-dependent defaults only when starting voice recognition.
STT_BACKEND = os.getenv("STT_BACKEND", "faster-whisper")


def speech_settings(cuda_available):
    device = os.getenv("DEVICE", "cuda" if cuda_available else "cpu")
    compute_type = os.getenv("COMPUTE_TYPE", "float16" if device == "cuda" else "int8")
    model = os.getenv("WHISPER_MODEL", "large-v3-turbo" if cuda_available else "base")
    return device, compute_type, model


# Comparison thresholds for grading history within the same course.
MIN_COMPARABLE_GRADES = 20
MIN_PEERS_PER_BAND = 5
LEVEL_GAP_PP = 5

SEMESTER_MIN_CGPA = {
    1: 1.00,
    2: 1.00,
    3: 1.25,
    4: 1.50,
    5: 1.75,
    6: 2.00,
    7: 2.25,
    8: 2.50,
}
