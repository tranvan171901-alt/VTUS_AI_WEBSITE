from __future__ import annotations

# config.py
# ------------------------------------------------------------
# Cấu hình tập trung cho VTUS AI
# - KHÔNG lưu API key cứng trong code (chỉ đọc từ env / .env / st.secrets)
# - Đồng bộ tham số với app.py và modules/brain.py
# ------------------------------------------------------------

import os
from pathlib import Path
from typing import Dict

try:
    from dotenv import load_dotenv

    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
except ImportError:
    pass


def _get_secret(key: str, default: str = "") -> str:
    val = (os.getenv(key) or "").strip()
    if val:
        return val
    try:
        import streamlit as st  # type: ignore

        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return default


def _num(key: str, default, cast=int):
    try:
        return cast(_get_secret(key, str(default)) or default)
    except (TypeError, ValueError):
        return default


# --- Đường dẫn thư mục dữ liệu ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
DATA_DIR.mkdir(exist_ok=True)
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

# --- API Keys (đọc từ biến môi trường / Streamlit Secrets) ---
GROQ_API_KEY = _get_secret("GROQ_API_KEY")
NVIDIA_API_KEY = _get_secret("NVIDIA_API_KEY")
GEMINI_API_KEY = _get_secret("GEMINI_API_KEY")
OPENROUTER_API_KEY = _get_secret("OPENROUTER_API_KEY")
SEARCH_API_KEY = _get_secret("SERPAPI_KEY")

# --- Tên các mô hình AI ---
GROQ_FAST_MODEL = _get_secret("GROQ_MODEL_2", "openai/gpt-oss-20b")
GROQ_PRO_MODEL = _get_secret("GROQ_MODEL_1", "openai/gpt-oss-120b")
NVIDIA_FAST_MODEL = _get_secret("NVIDIA_MODEL_1", "nvidia/nemotron-3-nano-30b-a3b")
NVIDIA_GEMMA_MODEL = _get_secret("NVIDIA_MODEL_2", "meta/llama-3.3-70b-instruct")
NVIDIA_DEEPSEEK_MODEL = _get_secret("NVIDIA_MODEL_3", "deepseek-ai/deepseek-r1-distill-qwen-32b")
GEMINI_DEFAULT_MODEL = _get_secret("GEMINI_MODEL_1", "gemini-2.5-flash")
OPENROUTER_AUTO_MODEL = _get_secret("OPENROUTER_FREE_AUTO", "openrouter/free")

MODEL_OPTIONS: Dict[str, str] = {
    "Groq · 20B (Fast)": f"groq:{GROQ_FAST_MODEL}",
    "NV · Nemotron 30B (Fast)": f"nvidia:{NVIDIA_FAST_MODEL}",
    "Gemini · Flash": f"gemini:{GEMINI_DEFAULT_MODEL}",
    "Groq · 120B (Pro)": f"groq:{GROQ_PRO_MODEL}",
    "NV · Gemma 4 31B": f"nvidia:{NVIDIA_GEMMA_MODEL}",
    "NV · DeepSeek V4.1": f"nvidia:{NVIDIA_DEEPSEEK_MODEL}",
    "OR · Auto Free": f"openrouter:{OPENROUTER_AUTO_MODEL}",
}

DEFAULT_MODEL = next(iter(MODEL_OPTIONS.values()))

# --- Giới hạn ngữ cảnh, tài liệu & thời gian chờ ---
MAX_HISTORY_TURNS = _num("MAX_HISTORY_TURNS", 12)
MAX_MESSAGE_CHARS = _num("MAX_MESSAGE_CHARS", 4000)
MAX_OUTPUT_TOKENS = _num("MAX_OUTPUT_TOKENS", 4096)
MAX_DOC_CHARS = _num("MAX_DOC_CHARS", 60000)

REQUEST_TIMEOUT = _num("LLM_TIMEOUT_SECONDS", 45.0, float)
SEARCH_TIMEOUT = _num("SEARCH_TIMEOUT_SECONDS", 6.0, float)
WEB_SEARCH_MODE = _get_secret("WEB_SEARCH_MODE", "auto").lower()

ALLOWED_UPLOAD_TYPES = ["pdf", "docx", "csv", "xlsx", "txt"]
