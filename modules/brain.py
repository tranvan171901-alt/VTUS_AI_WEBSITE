from __future__ import annotations

# modules/brain.py (Bản web - kết hợp Gemini Google Search Grounding + Tavily VN + đa model)
import base64
from datetime import datetime
import json
import logging
import mimetypes
import os
from pathlib import Path
import re
import time
from typing import Any, Dict, Iterator, List, Tuple
import urllib.error
import urllib.parse
import urllib.request

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    httpx = None  # type: ignore
    HAS_HTTPX = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger("brain")

try:
    from dotenv import load_dotenv
    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
except ImportError:
    pass

try:
    from modules.doc_reader import extract_text_from_uploaded_file
except Exception as _exc:
    extract_text_from_uploaded_file = None  # type: ignore[assignment]
    log.warning("Không nạp được modules.doc_reader (%s)", type(_exc).__name__)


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
    for name in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEYS"):
        for k in _split_keys(_get_secret(name)):
            if k not in keys:
                keys.append(k)
    return keys


# ----------------------------------------------------------------------
# Cấu hình API Keys & Model mặc định hợp lệ trên gói miễn phí
# ----------------------------------------------------------------------
GROQ_API_KEY = _get_secret("GROQ_API_KEY")
GEMINI_API_KEYS: List[str] = _get_gemini_keys()
GEMINI_API_KEY = GEMINI_API_KEYS[0] if GEMINI_API_KEYS else ""
NVIDIA_API_KEY = _get_secret("NVIDIA_API_KEY")
OPENROUTER_API_KEY = _get_secret("OPENROUTER_API_KEY")
TAVILY_API_KEY = _get_secret("TAVILY_API_KEY")
SEARCH_API_KEY = TAVILY_API_KEY or _get_secret("SERPAPI_KEY")

GEMINI_MODEL_1 = _get_secret("GEMINI_MODEL_1", "gemini-2.5-flash")
GROQ_MODEL_1 = _get_secret("GROQ_MODEL_1", "openai/gpt-oss-120b")
GROQ_MODEL_2 = _get_secret("GROQ_MODEL_2", "openai/gpt-oss-20b")
NVIDIA_MODEL_1 = _get_secret("NVIDIA_MODEL_1", "nvidia/nemotron-3-nano-30b-a3b")
NVIDIA_MODEL_2 = _get_secret("NVIDIA_MODEL_2", "meta/llama-3.3-70b-instruct")
NVIDIA_MODEL_3 = _get_secret("NVIDIA_MODEL_3", "deepseek-ai/deepseek-r1-distill-qwen-32b")
OPENROUTER_FREE_AUTO = _get_secret("OPENROUTER_FREE_AUTO", "openrouter/free")
OPENROUTER_GEMMA_FREE = _get_secret("OPENROUTER_GEMMA_FREE") or _get_secret(
    "OPENROUTER_VISION_FREE", "google/gemma-3-27b-it:free"
)

MAX_HISTORY_TURNS = _num("MAX_HISTORY_TURNS", 16)
MAX_MESSAGE_CHARS = _num("MAX_MESSAGE_CHARS", 6000)
MAX_OUTPUT_TOKENS = _num("MAX_OUTPUT_TOKENS", 4096)
REQUEST_TIMEOUT = _num("LLM_TIMEOUT_SECONDS", 45.0, float)
SEARCH_TIMEOUT = _num("SEARCH_TIMEOUT_SECONDS", 8.0, float)
MAX_DOC_CHARS = _num("MAX_DOC_CHARS", 60000)
WEB_SEARCH_MODE = _get_secret("WEB_SEARCH_MODE", "auto").lower()
ALLOW_CROSS_PROVIDER_FALLBACK = _bool("ALLOW_CROSS_PROVIDER_FALLBACK", True)
PREFER_GEMINI_GOOGLE_SEARCH = _bool("PREFER_GEMINI_GOOGLE_SEARCH", True)
GROQ_REASONING_EFFORT = _get_secret("GROQ_REASONING_EFFORT", "").lower()

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
_DOC_BLOCK_HEADER = "Dựa vào nội dung tệp dưới đây để trả lời:\n\n"
_DOC_QUESTION_SEP = "\n\n=== CÂU HỎI ===\n"

MODEL_OPTIONS: Dict[str, str] = {
    "Groq 20B (Fast)": f"groq:{GROQ_MODEL_2}",
    "NV Nemotron 30B (Fast)": f"nvidia:{NVIDIA_MODEL_1}",
    "Gemini 2.5 Flash (Google Search)": f"gemini:{GEMINI_MODEL_1}",
    "Groq 120B (Pro)": f"groq:{GROQ_MODEL_1}",
    "NV Llama 3.3 70B": f"nvidia:{NVIDIA_MODEL_2}",
    "NV DeepSeek Distill 32B": f"nvidia:{NVIDIA_MODEL_3}",
    "OR Auto Free": f"openrouter:{OPENROUTER_FREE_AUTO}",
    "OR Gemma Free": f"openrouter:{OPENROUTER_GEMMA_FREE}",
}

DEFAULT_MODEL = next(iter(MODEL_OPTIONS.values()))

_PRIORITY_ORDER: tuple[str, ...] = (
    f"groq:{GROQ_MODEL_2}",
    f"nvidia:{NVIDIA_MODEL_1}",
    f"gemini:{GEMINI_MODEL_1}",
    f"groq:{GROQ_MODEL_1}",
    f"nvidia:{NVIDIA_MODEL_2}",
    f"nvidia:{NVIDIA_MODEL_3}",
    f"openrouter:{OPENROUTER_FREE_AUTO}",
    f"openrouter:{OPENROUTER_GEMMA_FREE}",
)

FALLBACK_ORDER: Dict[str, tuple[str, ...]] = {
    target: tuple(m for m in _PRIORITY_ORDER if m != target)
    for target in MODEL_OPTIONS.values()
}

_HTTP: Any = None


def _http() -> Any:
    global _HTTP
    if not HAS_HTTPX:
        return None
    if _HTTP is None or _HTTP.is_closed:
        _HTTP = httpx.Client(
            timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=10.0),
            follow_redirects=True,
        )
    return _HTTP


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


class _SimpleResponse:
    def __init__(self, status_code: int, body_bytes: bytes, headers: Dict[str, str] | None = None):
        self.status_code = status_code
        self._body = body_bytes
        self.headers = {k.lower(): v for k, v in (headers or {}).items()}

    @property
    def text(self) -> str:
        return self._body.decode("utf-8", errors="replace")

    def read(self) -> bytes:
        return self._body

    def json(self) -> Any:
        return json.loads(self.text)

    def iter_lines(self) -> Iterator[str]:
        for line in self.text.splitlines():
            yield line

    def __enter__(self) -> "_SimpleResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    params: Dict[str, Any] | None = None,
    stream: bool = False,
    timeout: float | None = None,
) -> Any:
    req_timeout = timeout or REQUEST_TIMEOUT
    client = _http()
    if client is not None and timeout is None:
        if stream:
            return client.stream("POST", url, params=params, headers=headers, json=payload)
        return client.post(url, params=params, headers=headers, json=payload)

    full_url = url
    if params:
        sep = "&" if "?" in full_url else "?"
        full_url = f"{full_url}{sep}{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(
        full_url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=req_timeout) as resp:
            return _SimpleResponse(resp.status, resp.read(), dict(resp.headers))
    except urllib.error.HTTPError as exc:
        raw = exc.read() if hasattr(exc, "read") else b""
        return _SimpleResponse(exc.code, raw, dict(exc.headers or {}))
    except urllib.error.URLError as exc:
        raise LLMError(f"Lỗi kết nối mạng: {exc.reason}") from exc


def _check(resp: Any, label: str) -> None:
    if resp.status_code < 400:
        return
    if hasattr(resp, "read"):
        resp.read()
    try:
        retry_after = float((resp.headers or {}).get("retry-after", ""))
    except ValueError:
        retry_after = None
    raise LLMError(f"{label} HTTP {resp.status_code}: {resp.text[:250]}", resp.status_code, retry_after)


def _sse_json(resp: Any) -> Iterator[Dict[str, Any]]:
    for line in resp.iter_lines():
        line = (line or "").strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        if line == "[DONE]":
            return
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        err = obj.get("error")
        if err:
            code = err.get("code") if isinstance(err, dict) else None
            msg = err.get("message") if isinstance(err, dict) else err
            raise LLMError(f"Lỗi luồng: {str(msg)[:250]}", code if isinstance(code, int) else None)
        yield obj


_STYLE_MARK = "Phong cách phản hồi:"
_SEARCH_HEADER = "Dữ liệu tham khảo mới nhất từ Internet:"


def _strip_search_block(instruction: str) -> str:
    """Loại bỏ khối search_context cũ khi dùng trực tiếp Google Search của Gemini."""
    text = (instruction or "").strip()
    if _SEARCH_HEADER not in text:
        return text
    kept: List[str] = []
    for block in text.split("\n\n"):
        if not block.strip().startswith(_SEARCH_HEADER):
            kept.append(block)
    return "\n\n".join(kept).strip()


def build_system_instruction(
    base_instruction: str = "",
    long_term_memory: str = "",
    search_context: str = "",
) -> str:
    parts: List[str] = []
    if base_instruction.strip():
        parts.append(base_instruction.strip())
    if long_term_memory and long_term_memory.strip():
        parts.append(
            "Quy tắc & sở thích dài hạn của người dùng (luôn ưu tiên tuân thủ):\n"
            f"{long_term_memory.strip()}"
        )
    if search_context and search_context.strip():
        parts.append(
            f"{_SEARCH_HEADER}\n"
            f"{search_context.strip()}\n"
            "Nguyên tắc: Dùng dữ liệu tìm kiếm ở trên để trả lời tự nhiên, mạch lạc và có nhận định rõ ràng; "
            "ưu tiên số liệu mới nhất và nguồn chính thống Việt Nam; nếu có URL xuất hiện trong dữ liệu tìm kiếm thì ghi kèm "
            "đúng URL đó, tuyệt đối không tự bịa URL. Nếu dữ liệu tìm kiếm chưa đủ số liệu xác thực mới nhất, "
            "hãy nêu rõ điểm nào chưa có số liệu xác thực, không trả lời rập khuôn hay nhắc tới nguồn không liên quan."
        )
    if _STYLE_MARK not in base_instruction:
        parts.append(
            f"{_STYLE_MARK} Tự nhiên, mạch lạc, đúng trọng tâm bằng tiếng Việt (trừ khi được yêu cầu khác). "
            "Khi viết mã nguồn luôn đặt trong code block có tên ngôn ngữ. "
            "Nếu không chắc chắn số liệu hoặc đường dẫn, hãy nói rõ giới hạn thay vì đoán."
        )
        parts.append(f"Ngày hiện tại: {datetime.now():%d/%m/%Y}.")
    return "\n\n".join(parts)


_WEB_RE = re.compile(
    r"hôm nay|hiện (?:nay|tại|giờ)|mới nhất|gần đây|tin tức|tỷ giá|tỉ giá|giá bao nhiêu"
    r"|giá vàng|giá xăng|thời tiết|năm nay|tuần này|tháng này|cập nhật|thông tư|nghị định"
    r"|\b20\d{2}\b|latest|today|news|price|current|https?://",
    re.IGNORECASE,
)

_TODAY_RE = re.compile(
    r"hôm nay|hiện (?:nay|tại|giờ)|mới nhất|giá xăng|giá vàng|tỷ giá|tỉ giá|thời tiết|today|current",
    re.IGNORECASE,
)

_VI_DIACRITICS_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

_VN_TRUSTED_DOMAINS: List[str] = [
    "vnexpress.net",
    "tuoitre.vn",
    "thanhnien.vn",
    "dantri.com.vn",
    "vietnamnet.vn",
    "laodong.vn",
    "nld.com.vn",
    "baochinhphu.vn",
    "vtv.vn",
    "vov.vn",
    "cafef.vn",
    "vneconomy.vn",
    "petrolimex.com.vn",
    "pvoil.com.vn",
    "sjc.com.vn",
    "thuvienphapluat.vn",
    "vi.wikipedia.org",
]

_EXCLUDED_SOCIAL_DOMAINS: List[str] = [
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "threads.net",
    "youtube.com",
    "x.com",
    "twitter.com",
]


def needs_web(prompt: str) -> bool:
    mode = _get_secret("WEB_SEARCH_MODE", WEB_SEARCH_MODE).lower()
    if mode == "off":
        return False
    if mode == "always":
        return True
    return len(prompt or "") <= 500 and bool(_WEB_RE.search(prompt or ""))


_needs_web = needs_web


def _is_vietnamese_query(query: str) -> bool:
    lower = (query or "").lower()
    return bool(_VI_DIACRITICS_RE.search(lower)) or any(
        w in lower for w in ("viet nam", "vietnam", "gia xang", "gia vang", "ty gia", "hom nay")
    )


def _prepare_search_query(query: str) -> str:
    q = re.sub(r"\s+", " ", (query or "")).strip(" \t\r\n?!.")
    lower = q.lower()
    has_vn_hint = any(
        k in lower for k in ("việt nam", "viet nam", "vietnam", "tp.hcm", "hà nội", "sjc", "pvoil", "petrolimex")
    )
    if _is_vietnamese_query(q) and not has_vn_hint and len(q) <= 120:
        q = f"{q} Việt Nam"
    return q


def _call_tavily_once(api_key: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    resp = _post_json(
        "https://api.tavily.com/search",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        payload=payload,
        stream=False,
        timeout=SEARCH_TIMEOUT,
    )
    if resp.status_code >= 400:
        log.warning("Tavily HTTP %s: %s", resp.status_code, resp.text[:200])
        return {}
    return resp.json() or {}


def _tavily_search_direct(query: str, max_results: int = 4) -> Tuple[str, List[str]]:
    """Gọi Tavily API, ưu tiên trực tiếp các báo & nguồn chính thống tại Việt Nam."""
    api_key = _get_secret("TAVILY_API_KEY", TAVILY_API_KEY)
    if not api_key:
        return "", []
    try:
        search_q = _prepare_search_query(query)
        is_vn = _is_vietnamese_query(query)
        is_today = bool(_TODAY_RE.search(query))

        data: Dict[str, Any] = {}
        if is_vn:
            vn_payload: Dict[str, Any] = {
                "query": search_q,
                "topic": "general",
                "max_results": max_results,
                "search_depth": "basic",
                "include_answer": True,
                "include_domains": _VN_TRUSTED_DOMAINS,
            }
            if is_today:
                vn_payload["days"] = 3
            data = _call_tavily_once(api_key, vn_payload)

        if not (data.get("results") or data.get("answer")):
            broad_payload: Dict[str, Any] = {
                "query": search_q,
                "topic": "general",
                "max_results": max_results,
                "search_depth": "basic",
                "include_answer": True,
                "exclude_domains": _EXCLUDED_SOCIAL_DOMAINS,
            }
            data = _call_tavily_once(api_key, broad_payload)

        blocks: List[str] = []
        links: List[str] = []
        answer = str(data.get("answer") or "").strip()
        if answer:
            blocks.append(f"[Tóm tắt nhanh] {answer}")
        for idx, item in enumerate(data.get("results") or [], start=1):
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "Nguồn tham khảo").strip()
            url = str(item.get("url") or "").strip()
            content = str(item.get("content") or "").strip()[:500]
            pub_date = str(item.get("published_date") or "").strip()
            if not (title or content):
                continue
            blocks.append(
                f"[Nguồn {idx}] {title}\n"
                + (f"Ngày đăng: {pub_date}\n" if pub_date else "")
                + (f"URL: {url}\n" if url else "")
                + f"Nội dung: {content}"
            )
            if url:
                links.append(f"- [{title}]({url})")
        return "\n\n---\n\n".join(blocks), links
    except Exception as exc:
        log.warning("Tavily search lỗi: %s", exc)
        return "", []


def web_search(query: str, max_results: int = 4) -> Tuple[str, List[str]]:
    """Tìm kiếm Internet qua Tavily API hoặc modules.web_search."""
    q = (query or "").strip()
    if not q:
        return "", []

    ctx, links = _tavily_search_direct(q, max_results=max_results)
    if ctx:
        return ctx, links

    try:
        from modules import web_search as ws_mod  # type: ignore
        fn = getattr(ws_mod, "search_web", None) or getattr(ws_mod, "search", None)
        if callable(fn):
            res = fn(q, max_results=max_results)
            if isinstance(res, dict) and res.get("ok"):
                ctx = str(res.get("context_text") or "").strip()
                for item in res.get("results") or []:
                    if isinstance(item, dict) and item.get("url"):
                        t = str(item.get("title") or item["url"]).strip()
                        links.append(f"- [{t}]({item['url']})")
                if ctx:
                    return ctx, links
            elif isinstance(res, str) and res.strip():
                return res.strip(), []
    except Exception as exc:
        log.warning("Fallback modules.web_search lỗi: %s", exc)

    return "", []


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b.get("text", "")
            for b in content
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        )
    return str(content or "")


def _split_attached_docs(raw_prompt: str) -> Tuple[str, str]:
    text = (raw_prompt or "").strip()
    if text.startswith(_DOC_BLOCK_HEADER) and _DOC_QUESTION_SEP in text:
        doc_part, _, question_part = text[len(_DOC_BLOCK_HEADER):].partition(_DOC_QUESTION_SEP)
        return question_part.strip() or "Hãy phân tích nội dung chính.", doc_part.strip()
    return text, ""


def build_prompt(
    user_prompt: str,
    history: List[Dict[str, Any]] | None,
    system_instruction: str = "",
    media_parts: List[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    if system_instruction.strip():
        messages.append({"role": "system", "content": system_instruction.strip()})

    cleaned_turns: List[Dict[str, Any]] = []
    for turn in (history or [])[-MAX_HISTORY_TURNS:]:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role", "user")
        if role not in ("user", "assistant", "system"):
            role = "assistant" if role == "model" else "user"
        content = _extract_text_from_content(turn.get("content")).strip()[:MAX_MESSAGE_CHARS]
        if not content:
            continue
        if cleaned_turns and cleaned_turns[-1]["role"] == role:
            cleaned_turns[-1]["content"] += "\n\n" + content
        else:
            cleaned_turns.append({"role": role, "content": content})
    while cleaned_turns and cleaned_turns[0]["role"] != "user":
        cleaned_turns.pop(0)
    messages.extend(cleaned_turns)

    clean_q, doc_ctx = _split_attached_docs(user_prompt)
    text_body = (
        f"Tài liệu tham khảo đính kèm:\n\n{doc_ctx}\n\nCâu hỏi: {clean_q}"
        if doc_ctx
        else clean_q
    )

    if media_parts:
        messages.append({
            "role": "user",
            "content": [{"type": "text", "text": text_body}, *media_parts],
        })
    else:
        messages.append({"role": "user", "content": text_body})
    return messages


class BaseModelClient:
    provider = "base"
    LABEL = "Base"
    DEFAULT_MODEL = ""

    def __init__(self, model: str | None = None, temperature: float = 0.7, api_key: str | None = None):
        self.model = model or self.DEFAULT_MODEL
        self.temperature = temperature
        self._override_key = (api_key or "").strip() if api_key is not None else None

    def _api_key(self) -> str:
        raise NotImplementedError

    def _require_key(self) -> str:
        key = self._override_key if self._override_key is not None else self._api_key()
        if not key:
            raise LLMError(f"{self.provider.upper()}_API_KEY chưa được thiết lập.")
        return key

    def stream(self, messages: List[Dict[str, Any]], use_grounding: bool = False) -> Iterator[str]:
        raise NotImplementedError

    def generate(self, messages: List[Dict[str, Any]], use_grounding: bool = False) -> str:
        return "".join(self.stream(messages, use_grounding=use_grounding))


class _OpenAICompatClient(BaseModelClient):
    ENDPOINT = ""

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._require_key()}", "Content-Type": "application/json"}

    def _extra_payload(self) -> Dict[str, Any]:
        return {}

    def _build_payload(self, messages: List[Dict[str, Any]], stream: bool) -> Dict[str, Any]:
        normalized: List[Dict[str, Any]] = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                c = _extract_text_from_content(c)
            normalized.append({"role": m.get("role", "user"), "content": c})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": normalized,
            "temperature": self.temperature,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "stream": stream,
        }
        payload.update(self._extra_payload())
        return payload

    def stream(self, messages: List[Dict[str, Any]], use_grounding: bool = False) -> Iterator[str]:
        payload = self._build_payload(messages, stream=True)
        with _post_json(self.ENDPOINT, headers=self._headers(), payload=payload, stream=True) as resp:
            _check(resp, self.LABEL)
            for chunk in _sse_json(resp):
                choices = chunk.get("choices") or []
                first = choices[0] if choices and isinstance(choices[0], dict) else {}
                text = (first.get("delta") or {}).get("content")
                if isinstance(text, str) and text:
                    yield text


class GroqClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "groq", "Groq", GROQ_MODEL_2
    ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def _api_key(self) -> str:
        return _get_secret("GROQ_API_KEY", GROQ_API_KEY)

    def _extra_payload(self) -> Dict[str, Any]:
        effort = _get_secret("GROQ_REASONING_EFFORT", GROQ_REASONING_EFFORT).lower()
        if effort in ("low", "medium", "high") and "gpt-oss" in self.model.lower():
            return {"reasoning_effort": effort}
        return {}


class NvidiaClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "nvidia", "NVIDIA NIM", NVIDIA_MODEL_1
    ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"

    def _api_key(self) -> str:
        return _get_secret("NVIDIA_API_KEY", NVIDIA_API_KEY)


class OpenRouterClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "openrouter", "OpenRouter", OPENROUTER_FREE_AUTO
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def _api_key(self) -> str:
        return _get_secret("OPENROUTER_API_KEY", OPENROUTER_API_KEY)


class GeminiClient(BaseModelClient):
    provider, LABEL, DEFAULT_MODEL = "gemini", "Gemini", GEMINI_MODEL_1
    BASE = "https://generativelanguage.googleapis.com/v1beta/models/{model}:"
    STREAM_ENDPOINT = BASE + "streamGenerateContent"

    def _api_key(self) -> str:
        keys = _get_gemini_keys() or GEMINI_API_KEYS
        return keys[0] if keys else GEMINI_API_KEY

    def _headers(self) -> Dict[str, str]:
        return {"x-goog-api-key": self._require_key(), "Content-Type": "application/json"}

    @staticmethod
    def _to_gemini_parts(content: Any) -> List[Dict[str, Any]]:
        if isinstance(content, str):
            return [{"text": content}] if content.strip() else []
        if isinstance(content, list):
            parts: List[Dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text" and block.get("text"):
                    parts.append({"text": block["text"]})
                elif block.get("type") == "inline_data":
                    parts.append({
                        "inlineData": {
                            "mimeType": block["mime_type"],
                            "data": block["data"],
                        }
                    })
            return parts
        return []

    def _build_payload(self, messages: List[Dict[str, Any]], use_grounding: bool) -> Dict[str, Any]:
        system_parts: List[Dict[str, str]] = []
        contents: List[Dict[str, Any]] = []
        for m in messages:
            role = m.get("role", "user")
            if role == "system":
                txt = _extract_text_from_content(m.get("content")).strip()
                if txt:
                    system_parts.append({"text": txt})
                continue
            parts = self._to_gemini_parts(m.get("content"))
            if parts:
                contents.append({
                    "role": "model" if role in ("assistant", "model") else "user",
                    "parts": parts,
                })
        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": MAX_OUTPUT_TOKENS,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        if use_grounding:
            payload["tools"] = [{"google_search": {}}]
        return payload

    def stream(self, messages: List[Dict[str, Any]], use_grounding: bool = False) -> Iterator[str]:
        url = self.STREAM_ENDPOINT.format(model=self.model)
        # Nếu grounding bị từ chối (HTTP 400), tự thử lại ngay không bật tools
        for ground_flag in ([True, False] if use_grounding else [False]):
            payload = self._build_payload(messages, ground_flag)
            collected_links: List[str] = []
            emitted_any = False
            with _post_json(url, headers=self._headers(), payload=payload, params={"alt": "sse"}, stream=True) as resp:
                if resp.status_code == 400 and ground_flag:
                    if hasattr(resp, "read"):
                        resp.read()
                    continue
                _check(resp, self.LABEL)
                for chunk in _sse_json(resp):
                    cands = chunk.get("candidates") or []
                    if not cands or not isinstance(cands[0], dict):
                        continue
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    for p in parts:
                        if isinstance(p, dict) and not p.get("thought") and p.get("text"):
                            emitted_any = True
                            yield p["text"]
                    gc = (cands[0].get("groundingMetadata") or {}).get("groundingChunks") or []
                    for item in gc:
                        web = item.get("web") or {}
                        uri = web.get("uri")
                        title = web.get("title") or uri
                        if uri and uri not in collected_links:
                            collected_links.append(f"- [{title}]({uri})")
            if collected_links:
                yield "\n\n---\n**Nguồn tham khảo:**\n" + "\n".join(collected_links[:5])
            if emitted_any or not ground_flag:
                return


_PROVIDERS: Dict[str, Tuple[type, str]] = {
    "groq": (GroqClient, GROQ_MODEL_2),
    "nvidia": (NvidiaClient, NVIDIA_MODEL_1),
    "gemini": (GeminiClient, GEMINI_MODEL_1),
    "openrouter": (OpenRouterClient, OPENROUTER_FREE_AUTO),
}

_KEYS = {
    "gemini": lambda: bool(_get_gemini_keys() or GEMINI_API_KEYS),
    "groq": lambda: bool(_get_secret("GROQ_API_KEY", GROQ_API_KEY)),
    "nvidia": lambda: bool(_get_secret("NVIDIA_API_KEY", NVIDIA_API_KEY)),
    "openrouter": lambda: bool(_get_secret("OPENROUTER_API_KEY", OPENROUTER_API_KEY)),
}


def _normalize_model_target(model_name: str | None) -> str:
    raw = (model_name or "").strip()
    if not raw:
        return DEFAULT_MODEL
    if raw in MODEL_OPTIONS:
        return MODEL_OPTIONS[raw]
    if ":" in raw and raw.split(":", 1)[0] in _PROVIDERS:
        return raw
    if raw.startswith("gemini"):
        return f"gemini:{raw}"
    if raw.endswith(":free"):
        return f"openrouter:{raw}"
    if raw.startswith(("nvidia/", "deepseek-ai/", "meta/", "moonshotai/", "google/gemma")):
        return f"nvidia:{raw}"
    if "/" in raw:
        return f"openrouter:{raw}"
    return f"groq:{raw}"


def model_has_key(model_name: str | None) -> bool:
    return bool(_KEYS.get(_normalize_model_target(model_name).split(":", 1)[0], lambda: False)())


def _file_to_media_part(f: Any) -> tuple[Dict[str, Any] | None, str | None]:
    name = getattr(f, "name", "") or "file"
    lower = name.lower()
    raw_bytes = bytes(f.getvalue() or b"") if hasattr(f, "getvalue") else b""
    if not raw_bytes:
        return None, None
    mime, _ = mimetypes.guess_type(name)
    if lower.endswith(_IMAGE_EXTS):
        part = {
            "type": "inline_data",
            "mime_type": mime or "image/jpeg",
            "data": base64.b64encode(raw_bytes).decode("ascii"),
        }
        return part, f"Đã nạp ảnh: {name}"
    if lower.endswith(".pdf"):
        part = {
            "type": "inline_data",
            "mime_type": "application/pdf",
            "data": base64.b64encode(raw_bytes).decode("ascii"),
        }
        return part, f"Đã nạp PDF đa phương thức (đọc cả chữ và trang scan): {name}"
    return None, None


def build_enriched_prompt(
    user_prompt: str,
    uploaded_file=None,
) -> tuple[str, str | None, List[Dict[str, Any]]]:
    """Trả về (prompt_đã_ghép, ghi_chú_trạng_thái, danh_sách_media_parts_cho_Gemini)."""
    q = (user_prompt or "").strip() or "Hãy phân tích nội dung tệp/hình ảnh được đính kèm."
    if uploaded_file is None:
        return q, None, []
    files = list(uploaded_file) if isinstance(uploaded_file, (list, tuple)) else [uploaded_file]
    files = [f for f in files if f is not None]

    notes: List[str] = []
    blocks: List[str] = []
    media_parts: List[Dict[str, Any]] = []
    budget = MAX_DOC_CHARS

    for f in files:
        name = getattr(f, "name", "") or "tệp"
        lower = name.lower()

        if lower.endswith(_IMAGE_EXTS):
            part, note = _file_to_media_part(f)
            if part:
                media_parts.append(part)
                if note:
                    notes.append(note)
            continue

        if extract_text_from_uploaded_file is not None:
            res = extract_text_from_uploaded_file(f, max_chars=budget)
            if isinstance(res, dict) and res.get("ok"):
                text = str(res.get("text") or "")
                budget = max(0, budget - len(text))
                blocks.append(f"=== {name} ===\n{text}")
                notes.append(f"Đã đọc tệp: {name}")
                continue
            if lower.endswith(".pdf"):
                part, note = _file_to_media_part(f)
                if part:
                    media_parts.append(part)
                    if note:
                        notes.append(note)
                continue
            notes.append(str((res or {}).get("error") or f"Không đọc được {name}"))

    note_str = "; ".join(notes) or None
    if blocks:
        prompt = f"{_DOC_BLOCK_HEADER}" + "\n\n".join(blocks) + f"{_DOC_QUESTION_SEP}{q}"
        return prompt, note_str, media_parts
    return q, note_str, media_parts


_COOLDOWN: Dict[str, float] = {}


def stream_reply(
    prompt: str,
    history: List[Dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL,
    system_instruction: str = "",
    temperature: float = 0.7,
    media_parts: List[Dict[str, Any]] | None = None,
    use_grounding: bool = False,
) -> Iterator[str]:
    cleaned = (prompt or "").strip()
    if not cleaned and not media_parts:
        yield "Bạn chưa nhập nội dung câu hỏi."
        return

    clean_q, _ = _split_attached_docs(cleaned)
    want_web = bool(use_grounding or (not media_parts and needs_web(clean_q)))
    extra_links: List[str] = []
    effective_sys = system_instruction

    primary = _normalize_model_target(model_name)
    candidates = [primary, *FALLBACK_ORDER.get(primary, ())]

    # Khi hỏi thông tin mới trên web và có GEMINI_API_KEY, ưu tiên Gemini dùng Google Search Grounding
    gemini_target = f"gemini:{GEMINI_MODEL_1}"
    if (
        want_web
        and PREFER_GEMINI_GOOGLE_SEARCH
        and _KEYS["gemini"]()
        and (primary.startswith("gemini:") or ALLOW_CROSS_PROVIDER_FALLBACK)
    ):
        g_first = primary if primary.startswith("gemini:") else gemini_target
        candidates = [g_first, *[c for c in candidates if c != g_first]]

    if media_parts:
        candidates = [c for c in candidates if c.startswith("gemini:")] or [gemini_target]
    elif not ALLOW_CROSS_PROVIDER_FALLBACK:
        primary_provider = primary.split(":", 1)[0]
        candidates = [c for c in candidates if c.startswith(f"{primary_provider}:")] or [primary]

    now = time.monotonic()
    candidates = [c for c in candidates if _COOLDOWN.get(c, 0.0) <= now] + [
        c for c in candidates if _COOLDOWN.get(c, 0.0) > now
    ]

    # Chỉ gọi Tavily khi không dùng Gemini Google Search hoặc khi rơi sang model dự phòng
    tavily_loaded = _SEARCH_HEADER in effective_sys

    last_exc: Exception | None = None
    for target in candidates:
        provider, _, mod_id = target.partition(":")
        if not _KEYS.get(provider, lambda: False)():
            continue

        use_gemini_google = bool(want_web and provider == "gemini")
        if use_gemini_google:
            # Dùng trực tiếp Google Search của Gemini, tránh bị dữ liệu cũ từ Tavily làm nhiễu
            run_sys = _strip_search_block(effective_sys)
        else:
            if want_web and not tavily_loaded:
                search_ctx, extra_links = web_search(clean_q, max_results=4)
                tavily_loaded = True
                if search_ctx:
                    effective_sys = build_system_instruction(
                        base_instruction=effective_sys,
                        search_context=search_ctx,
                    )
            run_sys = effective_sys

        messages = build_prompt(
            user_prompt=cleaned or "Hãy phân tích nội dung đính kèm.",
            history=history or [],
            system_instruction=run_sys,
            media_parts=media_parts,
        )

        cls, default_m = _PROVIDERS[provider]
        keys = (_get_gemini_keys() or [GEMINI_API_KEY]) if provider == "gemini" else [None]
        for k in keys:
            client = cls(model=mod_id or default_m, temperature=temperature, api_key=k)
            emitted = False
            tail_buf = ""
            try:
                for chunk in client.stream(messages, use_grounding=use_gemini_google):
                    if chunk:
                        emitted = True
                        tail_buf += chunk
                        yield chunk
                if emitted:
                    if not use_gemini_google and extra_links and "**Nguồn tham khảo:**" not in tail_buf:
                        yield "\n\n---\n**Nguồn tham khảo:**\n" + "\n".join(extra_links[:4])
                    return
            except Exception as exc:
                if emitted:
                    raise LLMError(f"[Bị ngắt giữa chừng] {exc}") from exc
                last_exc = exc
                status = getattr(exc, "status", None)
                if status == 429:
                    _COOLDOWN[target] = time.monotonic() + 60.0
                elif status in (401, 403, 404, 410):
                    _COOLDOWN[target] = time.monotonic() + 180.0

    raise RuntimeError(f"Không gọi được model nào: {last_exc or 'Thiếu API key'}")


def generate_reply(
    prompt: str,
    history: List[Dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL,
    system_instruction: str = "",
    temperature: float = 0.7,
    media_parts: List[Dict[str, Any]] | None = None,
) -> str:
    return "".join(
        stream_reply(
            prompt=prompt,
            history=history,
            model_name=model_name,
            system_instruction=system_instruction,
            temperature=temperature,
            media_parts=media_parts,
        )
    )
