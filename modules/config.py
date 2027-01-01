from __future__ import annotations

"""
modules/config.py
Cấu hình tập trung duy nhất cho VTUS AI.
- KHÔNG lưu API key cứng trong code (chỉ đọc từ env / .env / st.secrets).
- Đồng bộ tham số giữa app.py, brain.py, model_router.py và các engine.
"""

import os
from pathlib import Path
import re
from typing import Dict, List, Tuple

try:
    from dotenv import load_dotenv

    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
except ImportError:
    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _parse_dotenv_file(env_path: Path) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    if not env_path.is_file():
        return parsed
    try:
        for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            k = key.strip()
            v = val.strip()
            if len(v) >= 2 and (
                (v.startswith('"') and v.endswith('"'))
                or (v.startswith("'") and v.endswith("'"))
            ):
                v = v[1:-1]
            if k:
                parsed[k] = v
    except Exception:
        pass
    return parsed


_LOCAL_ENV: Dict[str, str] = _parse_dotenv_file(_ENV_PATH)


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
    if key in _LOCAL_ENV and _LOCAL_ENV[key].strip():
        return _LOCAL_ENV[key].strip()
    return default


def _num(key: str, default, cast=int):
    try:
        return cast(_get_secret(key, str(default)) or default)
    except (TypeError, ValueError):
        return default


def _bool(key: str, default: bool = True) -> bool:
    raw = _get_secret(key, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _split_keys(raw: str) -> List[str]:
    if not raw:
        return []
    return [p.strip() for p in re.split(r"[\s,;]+", raw.strip()) if p and p.strip()]


def _get_gemini_keys() -> List[str]:
    keys: List[str] = []
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEYS"):
        for k in _split_keys(_get_secret(name)):
            if k not in keys:
                keys.append(k)
    return keys


def get_provider_keys(provider: str) -> List[str]:
    """Trả về tất cả API key khả dụng cho từng nhà cung cấp (hỗ trợ multi-key _2/_3/_KEYS)."""
    prov = (provider or "").strip().lower()
    if prov == "gemini":
        keys = _get_gemini_keys()
        if not keys and GEMINI_API_KEY:
            return [GEMINI_API_KEY]
        return keys

    prefix_map = {
        "groq": ("GROQ", GROQ_API_KEY),
        "nvidia": ("NVIDIA", NVIDIA_API_KEY),
        "openrouter": ("OPENROUTER", OPENROUTER_API_KEY),
    }
    entry = prefix_map.get(prov)
    if not entry:
        return []
    prefix, fallback = entry
    keys: List[str] = []
    for name in (
        f"{prefix}_API_KEY",
        f"{prefix}_API_KEY_2",
        f"{prefix}_API_KEY_3",
        f"{prefix}_API_KEYS",
    ):
        for k in _split_keys(_get_secret(name)):
            if k not in keys:
                keys.append(k)
    if fallback and fallback not in keys:
        keys.append(fallback)
    return keys


# --- Đường dẫn thư mục dữ liệu ---
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SESSIONS_DIR = DATA_DIR / "sessions"
LOGS_DIR = DATA_DIR / "logs"
IMAGES_DIR = DATA_DIR / "generated_images"
SHARED_DB = DATA_DIR / "vtus_shared.db"
DATA_DIR.mkdir(exist_ok=True)
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# --- API Keys (đọc từ biến môi trường / Streamlit Secrets) ---
GROQ_API_KEY = _get_secret("GROQ_API_KEY")
NVIDIA_API_KEY = _get_secret("NVIDIA_API_KEY")
GEMINI_API_KEYS: List[str] = _get_gemini_keys()
GEMINI_API_KEY = GEMINI_API_KEYS[0] if GEMINI_API_KEYS else ""
OPENROUTER_API_KEY = _get_secret("OPENROUTER_API_KEY")
TAVILY_API_KEY = _get_secret("TAVILY_API_KEY")
LANGSEARCH_API_KEY = _get_secret("LANGSEARCH_API_KEY")
SERPAPI_KEY = _get_secret("SERPAPI_KEY")
SEARCH_API_KEY = TAVILY_API_KEY or LANGSEARCH_API_KEY or SERPAPI_KEY

# --- Cloudflare Workers AI (Tạo hình ảnh) ---
CLOUDFLARE_IMAGE_MODEL = _get_secret("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-1-schnell")
CLOUDFLARE_IMAGE_FALLBACK_MODELS: Tuple[str, ...] = (
    "@cf/black-forest-labs/flux-1-schnell",
    "@cf/bytedance/stable-diffusion-xl-lightning",
    "@cf/stabilityai/stable-diffusion-xl-base-1.0",
)


def get_cloudflare_image_credentials() -> Tuple[str, str, str]:
    """Đọc động (token, account_id, custom_worker_url) từ env hoặc st.secrets (không lưu cứng key)."""
    token = ""
    for k in (
        "CLOUDFLARE_API_TOKEN",
        "CLOUDFLARE_API_KEY",
        "CLOUDFLARE_KEY",
        "CF_API_TOKEN",
        "CF_API_KEY",
        "CLOUDFLARE_WORKERS_AI_TOKEN",
    ):
        v = _get_secret(k)
        if v:
            token = v
            break

    account_id = ""
    for k in ("CLOUDFLARE_ACCOUNT_ID", "CF_ACCOUNT_ID", "ACCOUNT_ID"):
        v = _get_secret(k)
        if v:
            account_id = v
            break

    custom_url = ""
    for k in ("CLOUDFLARE_IMAGE_URL", "CLOUDFLARE_WORKER_URL", "CLOUDFLARE_ENDPOINT"):
        v = _get_secret(k)
        if v:
            custom_url = v
            break

    # Hỗ trợ trường hợp user gán nhầm nguyên URL endpoint vào CLOUDFLARE_ACCOUNT_ID
    if account_id.startswith(("http://", "https://")) and not custom_url:
        custom_url = account_id
        account_id = ""

    return token, account_id, custom_url


def _get_cloudflare_token() -> str:
    return get_cloudflare_image_credentials()[0]


CLOUDFLARE_API_TOKEN = _get_cloudflare_token()


def get_youtube_api_key() -> str:
    """Đọc động YouTube Data API v3 key từ env hoặc st.secrets (không lưu cứng key)."""
    for k in ("YOUTUBE_API_KEY", "YOUTUBE_DATA_API_KEY", "YT_API_KEY", "GOOGLE_YOUTUBE_API_KEY"):
        v = _get_secret(k)
        if v:
            return v
    return ""


YOUTUBE_API_KEY = get_youtube_api_key()

# --- Tên các mô hình AI mặc định ---
GEMINI_MODEL_1 = _get_secret("GEMINI_MODEL_1", "gemini-2.5-flash")
GEMINI_DEFAULT_MODEL = GEMINI_MODEL_1
GROQ_MODEL_1 = _get_secret("GROQ_MODEL_1", "openai/gpt-oss-120b")
GROQ_MODEL_2 = _get_secret("GROQ_MODEL_2", "openai/gpt-oss-20b")
GROQ_FAST_MODEL = GROQ_MODEL_2
GROQ_PRO_MODEL = GROQ_MODEL_1

NVIDIA_MODEL_1 = _get_secret("NVIDIA_MODEL_1", "nvidia/nemotron-3.5-bolt-e4b")
NVIDIA_MODEL_2 = _get_secret("NVIDIA_MODEL_2", "nvidia/llama-3.1-nemotron-70b-instruct")
NVIDIA_MODEL_3 = _get_secret("NVIDIA_MODEL_3", "deepseek-ai/deepseek-r1-distill-qwen-32b")
NVIDIA_FAST_MODEL = NVIDIA_MODEL_1
NVIDIA_LLAMA_MODEL = NVIDIA_MODEL_2
NVIDIA_DEEPSEEK_MODEL = NVIDIA_MODEL_3

OPENROUTER_FREE_AUTO = _get_secret("OPENROUTER_FREE_AUTO", "openrouter/free")
OPENROUTER_AUTO_MODEL = OPENROUTER_FREE_AUTO
OPENROUTER_GEMMA_FREE = _get_secret("OPENROUTER_GEMMA_FREE") or _get_secret(
    "OPENROUTER_VISION_FREE", "google/gemma-3-27b-it:free"
)

AUTO_MODEL_ID = "auto:smart"

MODEL_OPTIONS: Dict[str, str] = {
    "Auto (Thông minh)": AUTO_MODEL_ID,
    "Groq 20B (Nhanh)": f"groq:{GROQ_MODEL_2}",
    "NV Nemotron 3.5 Bolt E4B (Nhanh)": f"nvidia:{NVIDIA_MODEL_1}",
    "Gemini 2.5 Flash (Search & Ảnh)": f"gemini:{GEMINI_MODEL_1}",
    "Groq 120B (Suy luận mạnh)": f"groq:{GROQ_MODEL_1}",
    "NV Llama 3.1 Nemotron 70B": f"nvidia:{NVIDIA_MODEL_2}",
    "NV DeepSeek Distill 32B": f"nvidia:{NVIDIA_MODEL_3}",
    "OR Auto Free": f"openrouter:{OPENROUTER_FREE_AUTO}",
    "OR Gemma 27B Free": f"openrouter:{OPENROUTER_GEMMA_FREE}",
}

DEFAULT_MODEL = AUTO_MODEL_ID

_EXTRA_MODEL_KEY_RE = re.compile(r"^(GEMINI|GROQ|NVIDIA|OPENROUTER)_MODEL_([A-Z0-9_]+)$")


def _all_env_entries() -> Dict[str, str]:
    merged: Dict[str, str] = {}
    for k, v in _LOCAL_ENV.items():
        if isinstance(v, str) and v.strip():
            merged[str(k)] = v.strip()
    try:
        import streamlit as st  # type: ignore

        if hasattr(st, "secrets"):
            for k in st.secrets.keys():
                v = st.secrets[k]
                if isinstance(v, str) and v.strip():
                    merged[str(k)] = v.strip()
    except Exception:
        pass
    for k, v in os.environ.items():
        if isinstance(v, str) and v.strip():
            merged[str(k)] = v.strip()
    return merged


def discover_extra_models_from_secrets() -> List[Dict[str, str]]:
    """Tự động phát hiện thêm model phụ từ env/st.secrets mà KHÔNG động tới model mặc định đang chạy tốt."""
    builtin_ids = {
        ("gemini", _get_secret("GEMINI_MODEL_1", GEMINI_MODEL_1)),
        ("groq", _get_secret("GROQ_MODEL_1", GROQ_MODEL_1)),
        ("groq", _get_secret("GROQ_MODEL_2", GROQ_MODEL_2)),
        ("nvidia", _get_secret("NVIDIA_MODEL_1", NVIDIA_MODEL_1)),
        ("nvidia", _get_secret("NVIDIA_MODEL_2", NVIDIA_MODEL_2)),
        ("nvidia", _get_secret("NVIDIA_MODEL_3", NVIDIA_MODEL_3)),
        ("openrouter", _get_secret("OPENROUTER_FREE_AUTO", OPENROUTER_FREE_AUTO)),
        ("openrouter", _get_secret("OPENROUTER_GEMMA_FREE", OPENROUTER_GEMMA_FREE)),
    }
    legacy_nvidia = {
        "nvidia/nemotron-3-nano-30b-a3b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        "meta/llama-3.3-70b-instruct",
        "google/gemma-4-31b-it",
        "deepseek-ai/deepseek-v4.1-flash",
    }
    seen = set(builtin_ids)
    extras: List[Dict[str, str]] = []
    entries = _all_env_entries()
    for key in sorted(entries.keys()):
        m = _EXTRA_MODEL_KEY_RE.match(key)
        if not m:
            continue
        prov = m.group(1).lower()
        model_val = entries[key].strip()
        if not model_val or model_val.lower() in ("none", "null", "false", "0"):
            continue
        # Chỉ nhận giá trị hợp lý cho tên model (không nhầm key bí mật)
        if any(model_val.startswith(p) for p in ("gsk_", "nvapi-", "sk-or-", "AIza")):
            continue
        if prov == "nvidia" and model_val in legacy_nvidia:
            continue
        pair = (prov, model_val)
        if pair in seen:
            continue
        seen.add(pair)
        extras.append({"provider": prov, "model": model_val, "env_key": key})
    return extras

# --- Giới hạn ngữ cảnh, tài liệu & thời gian chờ ---
MAX_HISTORY_TURNS = _num("MAX_HISTORY_TURNS", 16)
MAX_MESSAGE_CHARS = _num("MAX_MESSAGE_CHARS", 12000)
MAX_OUTPUT_TOKENS = _num("MAX_OUTPUT_TOKENS", 8192)
MAX_DOC_CHARS = _num("MAX_DOC_CHARS", 60000)

REQUEST_TIMEOUT = _num("LLM_TIMEOUT_SECONDS", 60.0, float)
SEARCH_TIMEOUT = _num("SEARCH_TIMEOUT_SECONDS", 10.0, float)
WEB_SEARCH_MODE = _get_secret("WEB_SEARCH_MODE", "auto").lower()
ALLOW_CROSS_PROVIDER_FALLBACK = _bool("ALLOW_CROSS_PROVIDER_FALLBACK", True)
PREFER_GEMINI_GOOGLE_SEARCH = _bool("PREFER_GEMINI_GOOGLE_SEARCH", True)
GROQ_REASONING_EFFORT = _get_secret("GROQ_REASONING_EFFORT", "medium").lower()

ALLOWED_UPLOAD_TYPES = [
    "pdf",
    "docx",
    "doc",
    "csv",
    "xlsx",
    "xls",
    "pptx",
    "txt",
    "png",
    "jpg",
    "jpeg",
    "webp",
]


def all_configured_secrets() -> List[str]:
    """Trả về danh sách các secret đã cấu hình (chỉ dùng nội bộ để che log)."""
    vals: List[str] = []
    cf_tok, _, _ = get_cloudflare_image_credentials()
    yt_key = get_youtube_api_key()
    for candidate in (
        GROQ_API_KEY,
        NVIDIA_API_KEY,
        OPENROUTER_API_KEY,
        TAVILY_API_KEY,
        LANGSEARCH_API_KEY,
        SERPAPI_KEY,
        CLOUDFLARE_API_TOKEN,
        cf_tok,
        YOUTUBE_API_KEY,
        yt_key,
        *GEMINI_API_KEYS,
        *get_provider_keys("gemini"),
        *get_provider_keys("groq"),
        *get_provider_keys("nvidia"),
        *get_provider_keys("openrouter"),
        _get_secret("VTUS_ACCESS_PASSWORD"),
        _get_secret("VTUS_ACCESS_PIN"),
        _get_secret("VTUS_BACKUP_GITHUB_TOKEN"),
        _get_secret("GITHUB_BACKUP_TOKEN"),
    ):
        if candidate and candidate not in vals:
            vals.append(candidate)
    return vals
