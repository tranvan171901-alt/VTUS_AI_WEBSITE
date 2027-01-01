from __future__ import annotations

"""
modules/brain.py
Tầng kết nối đa nhà cung cấp AI (Groq, NVIDIA NIM, Gemini, OpenRouter).
- Tích hợp cấu hình thống nhất từ modules.config
- Tích hợp modules.model_router (phân loại nhiệm vụ, chọn model, telemetry & cooldown)
- Che giấu API key khỏi thông báo lỗi/log qua modules.security
- Hỗ trợ streaming thinking + text, retry thông minh, timeout control và fallback an toàn.
"""

import base64
from contextlib import contextmanager
from datetime import datetime
import json
import logging
import mimetypes
import threading
import time
import re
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

from modules import config, model_router, shared_store, system_clock
from modules.security import redact_secrets

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
log = logging.getLogger("brain")

try:
    from modules.doc_reader import extract_text_from_uploaded_file
except Exception as _exc:
    extract_text_from_uploaded_file = None  # type: ignore[assignment]
    log.warning("Không nạp được modules.doc_reader (%s)", type(_exc).__name__)


# Re-export các helper & hằng số cấu hình để tương thích ngược tuyệt đối
_get_secret = config._get_secret
_num = config._num
_bool = config._bool
_split_keys = config._split_keys
_get_gemini_keys = config._get_gemini_keys

GROQ_API_KEY = config.GROQ_API_KEY
NVIDIA_API_KEY = config.NVIDIA_API_KEY
GEMINI_API_KEYS: List[str] = config.GEMINI_API_KEYS
GEMINI_API_KEY = config.GEMINI_API_KEY
OPENROUTER_API_KEY = config.OPENROUTER_API_KEY
TAVILY_API_KEY = config.TAVILY_API_KEY
LANGSEARCH_API_KEY = config.LANGSEARCH_API_KEY
SEARCH_API_KEY = config.SEARCH_API_KEY

GEMINI_MODEL_1 = config.GEMINI_MODEL_1
GROQ_MODEL_1 = config.GROQ_MODEL_1
GROQ_MODEL_2 = config.GROQ_MODEL_2
NVIDIA_MODEL_1 = config.NVIDIA_MODEL_1
NVIDIA_MODEL_2 = config.NVIDIA_MODEL_2
NVIDIA_MODEL_3 = config.NVIDIA_MODEL_3
OPENROUTER_FREE_AUTO = config.OPENROUTER_FREE_AUTO
OPENROUTER_GEMMA_FREE = config.OPENROUTER_GEMMA_FREE

MAX_HISTORY_TURNS = config.MAX_HISTORY_TURNS
MAX_MESSAGE_CHARS = config.MAX_MESSAGE_CHARS
MAX_OUTPUT_TOKENS = config.MAX_OUTPUT_TOKENS
REQUEST_TIMEOUT = config.REQUEST_TIMEOUT
SEARCH_TIMEOUT = config.SEARCH_TIMEOUT
MAX_DOC_CHARS = config.MAX_DOC_CHARS
WEB_SEARCH_MODE = config.WEB_SEARCH_MODE
ALLOW_CROSS_PROVIDER_FALLBACK = config.ALLOW_CROSS_PROVIDER_FALLBACK
PREFER_GEMINI_GOOGLE_SEARCH = config.PREFER_GEMINI_GOOGLE_SEARCH
GROQ_REASONING_EFFORT = config.GROQ_REASONING_EFFORT

AUTO_MODEL_ID = config.AUTO_MODEL_ID
MODEL_OPTIONS: Dict[str, str] = config.MODEL_OPTIONS
DEFAULT_MODEL = config.DEFAULT_MODEL

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")
_DOC_BLOCK_HEADER = "Dựa vào nội dung tệp dưới đây để trả lời:\n\n"
_DOC_QUESTION_SEP = "\n\n=== CÂU HỎI ===\n"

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
    for target in _PRIORITY_ORDER
}
FALLBACK_ORDER[AUTO_MODEL_ID] = _PRIORITY_ORDER

_STATE_LOCK = threading.RLock()
_COOLDOWN: Dict[str, float] = {}
_KEY_COOLDOWN: Dict[str, float] = {}
_HTTP: Any = None


def _safe_error_text(text: str) -> str:
    return redact_secrets(text, config.all_configured_secrets())


def _http() -> Any:
    global _HTTP
    if not HAS_HTTPX:
        return None
    with _STATE_LOCK:
        if _HTTP is None or _HTTP.is_closed:
            _HTTP = httpx.Client(
                timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=10.0),
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
                follow_redirects=True,
            )
        return _HTTP


class LLMError(RuntimeError):
    def __init__(self, message: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(_safe_error_text(message))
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


@contextmanager
def _post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    params: Dict[str, Any] | None = None,
    stream: bool = False,
    timeout: float | None = None,
) -> Iterator[Any]:
    req_timeout = timeout or REQUEST_TIMEOUT
    client = _http()
    if client is not None and timeout is None:
        try:
            if stream:
                with client.stream("POST", url, params=params, headers=headers, json=payload) as resp:
                    yield resp
                return
            resp = client.post(url, params=params, headers=headers, json=payload)
            yield resp
            return
        except Exception as exc:
            if HAS_HTTPX and isinstance(exc, httpx.TimeoutException):
                raise LLMError(f"Hết thời gian chờ phản hồi từ nhà cung cấp ({req_timeout:.0f}s).", status=504) from exc
            if HAS_HTTPX and isinstance(exc, httpx.RequestError):
                raise LLMError(f"Lỗi kết nối tới nhà cung cấp: {exc}", status=503) from exc
            raise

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
            yield _SimpleResponse(resp.status, resp.read(), dict(resp.headers))
    except urllib.error.HTTPError as exc:
        raw = exc.read() if hasattr(exc, "read") else b""
        yield _SimpleResponse(exc.code, raw, dict(exc.headers or {}))
    except TimeoutError as exc:
        raise LLMError(f"Hết thời gian chờ phản hồi ({req_timeout:.0f}s).", status=504) from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"Lỗi kết nối mạng: {exc.reason}", status=503) from exc


def _check(resp: Any, label: str) -> None:
    if resp.status_code < 400:
        return
    if hasattr(resp, "read"):
        try:
            resp.read()
        except Exception:
            pass
    try:
        retry_after = float((resp.headers or {}).get("retry-after", ""))
    except ValueError:
        retry_after = None
    raise LLMError(
        _safe_error_text(f"{label} HTTP {resp.status_code}: {resp.text[:250]}"),
        resp.status_code,
        retry_after,
    )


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
            raise LLMError(
                _safe_error_text(f"Lỗi luồng: {str(msg)[:250]}"),
                code if isinstance(code, int) else None,
            )
        yield obj


_STYLE_MARK = "Phong cách phản hồi:"
_SEARCH_HEADER = "Dữ liệu tham khảo mới nhất từ Internet:"


def _strip_search_block(instruction: str) -> str:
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
    persona_instruction: str = "",
    reasoning_mode: str = "balanced",
    doc_context: str = "",
    search_mode: str = "auto",
) -> str:
    s_mode = (search_mode or "auto").strip().lower()
    parts: List[str] = [
        "[SYSTEM INSTRUCTIONS]\n"
        "Bạn là VTUS AI — một trợ lý AI đa mô hình thông minh, trung thực, giao tiếp tự nhiên và giải quyết vấn đề thực tế."
    ]
    if base_instruction.strip():
        parts.append(f"[TASK CONTEXT & EXECUTION RULES]\n{base_instruction.strip()}")
    if persona_instruction.strip():
        parts.append(f"[USER RULES & PREFERENCES]\n{persona_instruction.strip()}")
    if long_term_memory and long_term_memory.strip():
        parts.append(
            "[LONG-TERM MEMORY]\n"
            f"{long_term_memory.strip()}"
        )
    if doc_context and doc_context.strip():
        parts.append(
            "[CONVERSATION DOCUMENTS & KNOWLEDGE BASE]\n"
            f"{doc_context.strip()}\n"
            "Nguyên tắc tài liệu: Chỉ khẳng định thông tin có thật trong tài liệu; nếu thiếu dữ liệu, nói rõ phần nào không có."
        )
    if search_context and search_context.strip():
        parts.append(
            f"[WEB SEARCH STATUS: ĐANG BẬT ({s_mode}) · ĐÃ TRUY XUẤT]\n"
            f"{_SEARCH_HEADER}\n"
            f"{search_context.strip()}\n"
            "Nguyên tắc tra cứu & trung thực dữ liệu:\n"
            "- Ưu tiên tài liệu chính thức của nhà cung cấp, đối chiếu mốc thời gian và số liệu từ các nguồn trên.\n"
            "- Phân biệt rõ: dữ kiện đã xác minh từ nguồn, phần suy luận/phân tích, và điều chưa có dữ liệu xác nhận.\n"
            "- Tuyệt đối KHÔNG tự bịa URL, giá API, tên model, phiên bản hoặc sự kiện không có trong nguồn."
        )
    else:
        if s_mode == "off":
            parts.append(
                "[WEB SEARCH STATUS: TẮT (theo lựa chọn của người dùng)]\n"
                "Nguyên tắc trung thực dữ liệu: Không bịa đặt giá API, tên model mới, phiên bản phần mềm hoặc số liệu thời sự. "
                "Nếu cần dữ liệu trực tuyến mới nhất, hãy nhắc người dùng bật chế độ Tìm kiếm Internet."
            )
        else:
            parts.append(
                f"[WEB SEARCH STATUS: ĐANG BẬT ({s_mode}) — Công cụ tìm kiếm Internet của VTUS AI đang hoạt động]\n"
                "TUYỆT ĐỐI KHÔNG nói rằng bạn 'không có quyền truy cập Internet' hay 'không kết nối được mạng'. "
                "Lượt hỏi này chưa cần chạy truy vấn tìm kiếm hoặc chưa thu được kết quả xác thực; "
                "vì vậy KHÔNG được tự bịa đặt giá API, tên model mới hay số liệu thời gian thực chưa xác minh—hãy nêu rõ giới hạn dữ liệu và đề xuất bật 'Luôn tìm' nếu người dùng muốn tra cứu web ngay."
            )
    if reasoning_mode == "fast" and not search_context and not doc_context:
        parts.append(
            "Chế độ Nhanh: Trả lời ngắn gọn, tự nhiên, đi thẳng vào trọng tâm. "
            "Không dùng thẻ HTML `<br>`, `<sub>`, `<sup>`; không bịa URL hay số liệu thời sự."
        )
        parts.append(system_clock.format_clock_context())
        return "\n\n".join(parts)

    if reasoning_mode == "deep":
        parts.append(
            "Chế độ Suy luận sâu: Phân tích bản chất vấn đề, tách các khía cạnh/ràng buộc, "
            "tự kiểm tra giả định, phát hiện chỗ thiếu dữ liệu và kiểm tra trường hợp biên trước khi kết luận."
        )
    elif reasoning_mode == "fast":
        parts.append("Chế độ Nhanh: Trả lời ngắn gọn, súc tích, đi thẳng vào kết quả chính.")

    if _STYLE_MARK not in base_instruction:
        parts.append(
            f"{_STYLE_MARK} Tự nhiên như trợ lý thực sự, đi thẳng vào câu trả lời. "
            "KHÔNG mở đầu sáo rỗng hay lặp lại câu chào mẫu (như 'Xin chào! Tôi là VTUS AI...'), không lạm dụng emoji. "
            "Điều chỉnh độ dài phù hợp với câu hỏi (câu hỏi đơn giản trả lời ngắn gọn; thiếu thông tin quan trọng thì hỏi lại ngắn gọn). "
            "Quy tắc định dạng Markdown thuần & công thức toán: TUYỆT ĐỐI KHÔNG tự chèn thẻ HTML `<br>`, `<br/>`, `<br />`, `<sub>` hoặc `<sup>` để xuống dòng hay định dạng văn bản; "
            "dùng xuống dòng Markdown thuần ngoài bảng và dùng dấu `; ` hoặc ` / ` bên trong ô bảng Markdown. "
            "CẤM sinh LaTeX lỗi: không để thiếu dấu `$` đóng/mở, không viết `\\\\frac`/`\\\\alpha` (chỉ dùng 1 dấu gạch chéo hoặc Unicode), "
            "không viết lệnh LaTeX rời (`\\frac`, `\\sqrt`, `\\leq`, `\\alpha`) bên ngoài `$...$`/`$$...$$`, "
            "và TUYỆT ĐỐI KHÔNG nhét cụm tiếng Việt có dấu vào trong `\\text{...}`. "
            "Ưu tiên kí hiệu toán Unicode sạch (`α, β, Δ, ≤, ≥, ≠, ≈, ×, ÷, ±, √, ∑, ∫, ∞, →, ⇒, ², ³, ₀, ₁, ₂, °`) cho tài liệu Word/bảng biểu. "
            "Khi viết mã nguồn luôn đặt trong code block có tên ngôn ngữ. Trả lời bằng tiếng Việt trừ khi được yêu cầu ngôn ngữ khác."
        )
        parts.append(system_clock.format_clock_context())
    return "\n\n".join(parts)


_WEB_RE = re.compile(
    r"hôm nay|hôm qua|tối qua|đêm qua|rạng sáng|sáng nay|chiều nay|tối nay"
    r"|hiện (?:nay|tại|giờ)|mới nhất|gần đây|tin tức|tin nóng|thời sự|biến động|diễn biến"
    r"|vừa xảy ra|mới xảy ra|chuyện gì|chiến sự|xung đột|bầu cử|chính sách|bão|lũ|động đất"
    r"|tỷ giá|tỉ giá|giá bao nhiêu|giá vàng|sjc|pnj|doji|giá xăng|giá điện|giá dầu|lãi suất"
    r"|giá bitcoin|bitcoin|\bbtc\b|\beth\b|crypto|giá cổ phiếu|chứng khoán|vn-?index|thời tiết"
    r"|tuần này|tuần qua|tháng này|cập nhật|thông tư|nghị định|phiên bản mới|ra mắt"
    r"|bảng xếp hạng|\bbxh\b|lịch thi đấu|kết quả(?:\s+bóng\s+đá|\s+trận|\s+xổ\s+số)?|tỷ số|tỉ số"
    r"|bóng đá|vòng đấu|ghi bàn|chuyển nhượng|trực tiếp|highlight"
    r"|ngoại hạng anh|premier league|champions league|\bc1\b|europa league|la liga|serie a|bundesliga|ligue 1"
    r"|v-?league|aff cup|asean cup|sea games|world cup|euro\s*20\d{2}|đội tuyển việt nam|\bđt\s*việt\s*nam\b|\bu23\b"
    r"|arsenal|liverpool|man\s*city|man\s*utd|manchester|\bchelsea\b|tottenham|real\s*madrid|barcelona|\bbarca\b|bayern|\bpsg\b|juventus|inter\s*milan|ac\s*milan"
    r"|\b(?:ai|llm|chatbot|mô hình|model)\b.{0,30}\b(?:mạnh nhất|tốt nhất|hàng đầu|đứng đầu|xếp hạng|top|leaderboard|benchmark)\b"
    r"|latest|today|yesterday|breaking|news|current price|release notes|score|fixture|standings|https?://",
    re.IGNORECASE,
)

_CASUAL_SKIP_WEB_RE = re.compile(
    r"^\s*(?:xin\s+chào|chào(?:\s+bạn|\s+ad|\s+ai)?|hi|hello|hey|alo|ok|oke|cảm\s+ơn|thanks?"
    r"|bạn\s+là\s+ai.*|mày\s+là\s+ai.*|bạn\s+tên\s+gì.*|bạn\s+làm\s+được\s+gì.*"
    r"|[\d\s+\-*/().^×÷%=]+\s*(?:bằng\s+(?:mấy|bao\s+nhiêu)|là\s+(?:mấy|bao\s+nhiêu))?)\s*[?!.]*\s*$",
    re.IGNORECASE,
)

_NO_LINKS_RE = re.compile(
    r"\b(?:không\s+cần\s+(?:nguồn|link|trích\s+dẫn)|không\s+chèn\s+(?:link|nguồn)|đừng\s+gửi\s+link|no\s+links?|no\s+sources?)\b",
    re.IGNORECASE,
)


def user_forbids_links(prompt: str) -> bool:
    return bool(_NO_LINKS_RE.search(prompt or ""))


def needs_web(prompt: str) -> bool:
    mode = _get_secret("WEB_SEARCH_MODE", WEB_SEARCH_MODE).lower()
    if mode == "off":
        return False
    if mode == "always":
        return True
    cleaned = (prompt or "").strip()
    if not cleaned or len(cleaned) > 600 or _CASUAL_SKIP_WEB_RE.match(cleaned):
        return False
    return bool(_WEB_RE.search(cleaned))


_needs_web = needs_web


def web_search(query: str, max_results: int = 4, deep_read: bool = False) -> Tuple[str, List[str]]:
    """Tìm kiếm Internet thống nhất qua modules.web_search."""
    q = (query or "").strip()
    if not q:
        return "", []
    try:
        from modules import web_search as ws_mod  # type: ignore

        fn = getattr(ws_mod, "search_web", None) or getattr(ws_mod, "search", None)
        if callable(fn):
            try:
                res = fn(q, max_results=max_results, deep_read=deep_read)
            except TypeError:
                res = fn(q, max_results=max_results)
            links: List[str] = []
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
        log.warning("modules.web_search lỗi: %s", _safe_error_text(str(exc)))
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


class _ThinkTagSplitter:
    """Tách thẻ <think>...</think> khi model trả reasoning lẫn trong content stream."""

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, text: str) -> Iterator[Tuple[str, str]]:
        if not text:
            return
        self._buf += text
        while self._buf:
            if self._in_think:
                end_idx = self._buf.find("</think>")
                if end_idx != -1:
                    chunk = self._buf[:end_idx]
                    self._buf = self._buf[end_idx + len("</think>"):]
                    self._in_think = False
                    if chunk:
                        yield ("thought", chunk)
                    continue
                if len(self._buf) > 10:
                    emit = self._buf[:-10]
                    self._buf = self._buf[-10:]
                    yield ("thought", emit)
                break
            else:
                start_idx = self._buf.find("<think>")
                if start_idx != -1:
                    before = self._buf[:start_idx]
                    self._buf = self._buf[start_idx + len("<think>"):]
                    self._in_think = True
                    if before:
                        yield ("text", before)
                    continue
                if len(self._buf) > 8:
                    emit = self._buf[:-8]
                    self._buf = self._buf[-8:]
                    yield ("text", emit)
                break

    def flush(self) -> Iterator[Tuple[str, str]]:
        if self._buf:
            yield ("thought" if self._in_think else "text", self._buf)
            self._buf = ""


class BaseModelClient:
    provider = "base"
    LABEL = "Base"
    DEFAULT_MODEL = ""

    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.7,
        api_key: str | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ):
        self.model = model or self.DEFAULT_MODEL
        self.temperature = temperature
        self._override_key = (api_key or "").strip() if api_key is not None else None
        self.max_tokens = max_tokens or MAX_OUTPUT_TOKENS
        self.reasoning_effort = (reasoning_effort or "").strip().lower()
        self.last_usage: Dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

    def _api_key(self) -> str:
        raise NotImplementedError

    def _require_key(self) -> str:
        key = self._override_key if self._override_key is not None else self._api_key()
        if not key:
            raise LLMError(f"{self.provider.upper()}_API_KEY chưa được thiết lập.")
        return key

    def stream_events(
        self,
        messages: List[Dict[str, Any]],
        use_grounding: bool = False,
    ) -> Iterator[Tuple[str, str]]:
        raise NotImplementedError

    def stream(self, messages: List[Dict[str, Any]], use_grounding: bool = False) -> Iterator[str]:
        for kind, text in self.stream_events(messages, use_grounding=use_grounding):
            if kind == "text" and text:
                yield text

    def generate(self, messages: List[Dict[str, Any]], use_grounding: bool = False) -> str:
        return "".join(self.stream(messages, use_grounding=use_grounding))


class _OpenAICompatClient(BaseModelClient):
    ENDPOINT = ""

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._require_key()}", "Content-Type": "application/json"}

    def _extra_payload(self, include_reasoning: bool = True) -> Dict[str, Any]:
        return {}

    def _build_payload(
        self,
        messages: List[Dict[str, Any]],
        stream: bool,
        include_reasoning: bool = True,
        include_usage: bool = True,
    ) -> Dict[str, Any]:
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
            "max_tokens": self.max_tokens,
            "stream": stream,
        }
        if stream and include_usage:
            payload["stream_options"] = {"include_usage": True}
        payload.update(self._extra_payload(include_reasoning=include_reasoning))
        return payload

    def stream_events(
        self,
        messages: List[Dict[str, Any]],
        use_grounding: bool = False,
    ) -> Iterator[Tuple[str, str]]:
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        has_extra = bool(self._extra_payload(include_reasoning=True))
        attempts: List[Tuple[bool, bool]] = (
            [(True, True), (False, True), (False, False)]
            if has_extra
            else [(False, True), (False, False)]
        )
        for idx, (include_reasoning, include_usage) in enumerate(attempts):
            payload = self._build_payload(
                messages,
                stream=True,
                include_reasoning=include_reasoning,
                include_usage=include_usage,
            )
            splitter = _ThinkTagSplitter()
            with _post_json(self.ENDPOINT, headers=self._headers(), payload=payload, stream=True) as resp:
                if resp.status_code in (400, 422) and idx + 1 < len(attempts):
                    if hasattr(resp, "read"):
                        resp.read()
                    continue
                _check(resp, self.LABEL)
                for chunk in _sse_json(resp):
                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        self.last_usage["prompt_tokens"] = int(
                            usage.get("prompt_tokens") or self.last_usage["prompt_tokens"]
                        )
                        self.last_usage["completion_tokens"] = int(
                            usage.get("completion_tokens") or self.last_usage["completion_tokens"]
                        )
                    choices = chunk.get("choices") or []
                    first = choices[0] if choices and isinstance(choices[0], dict) else {}
                    delta = first.get("delta") or {}
                    reasoning = delta.get("reasoning") or delta.get("reasoning_content")
                    if isinstance(reasoning, str) and reasoning:
                        yield ("thought", reasoning)
                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        yield from splitter.feed(text)
                yield from splitter.flush()
                return


class GroqClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "groq", "Groq", GROQ_MODEL_2
    ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"

    def _api_key(self) -> str:
        keys = config.get_provider_keys("groq")
        return keys[0] if keys else _get_secret("GROQ_API_KEY", GROQ_API_KEY)

    def _extra_payload(self, include_reasoning: bool = True) -> Dict[str, Any]:
        if not include_reasoning:
            return {}
        effort = self.reasoning_effort or _get_secret("GROQ_REASONING_EFFORT", GROQ_REASONING_EFFORT).lower()
        if effort in ("low", "medium", "high") and any(
            k in self.model.lower() for k in ("gpt-oss", "qwen", "deepseek")
        ):
            return {"reasoning_effort": effort}
        return {}


class NvidiaClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "nvidia", "NVIDIA NIM", NVIDIA_MODEL_1
    ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"

    def _api_key(self) -> str:
        keys = config.get_provider_keys("nvidia")
        return keys[0] if keys else _get_secret("NVIDIA_API_KEY", NVIDIA_API_KEY)


class OpenRouterClient(_OpenAICompatClient):
    provider, LABEL, DEFAULT_MODEL = "openrouter", "OpenRouter", OPENROUTER_FREE_AUTO
    ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"

    def _api_key(self) -> str:
        keys = config.get_provider_keys("openrouter")
        return keys[0] if keys else _get_secret("OPENROUTER_API_KEY", OPENROUTER_API_KEY)

    def _headers(self) -> Dict[str, str]:
        headers = super()._headers()
        headers["X-Title"] = "VTUS AI"
        return headers

    def _build_payload(
        self,
        messages: List[Dict[str, Any]],
        stream: bool,
        include_reasoning: bool = True,
        include_usage: bool = True,
    ) -> Dict[str, Any]:
        normalized: List[Dict[str, Any]] = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts: List[Dict[str, Any]] = []
                for block in c:
                    if not isinstance(block, dict):
                        continue
                    if block.get("type") == "text" and block.get("text"):
                        parts.append({"type": "text", "text": block["text"]})
                    elif block.get("type") == "inline_data" and str(block.get("mime_type", "")).startswith("image/"):
                        mime = block["mime_type"]
                        b64 = block.get("data", "")
                        if b64:
                            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
                normalized.append({"role": m.get("role", "user"), "content": parts or _extract_text_from_content(c)})
            else:
                normalized.append({"role": m.get("role", "user"), "content": c})
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": normalized,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }
        if stream and include_usage:
            payload["stream_options"] = {"include_usage": True}
        payload.update(self._extra_payload(include_reasoning=include_reasoning))
        return payload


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

    def _thinking_config(self) -> Dict[str, Any] | None:
        effort = self.reasoning_effort
        if "2.5" not in self.model and "3" not in self.model:
            return None
        if effort == "low":
            return {"thinkingBudget": 512, "includeThoughts": False}
        if effort == "high":
            return {"thinkingBudget": 8192, "includeThoughts": True}
        if effort == "medium":
            return {"thinkingBudget": 2048, "includeThoughts": True}
        return {"includeThoughts": True}

    def _build_payload(
        self,
        messages: List[Dict[str, Any]],
        use_grounding: bool,
        include_thinking: bool = True,
    ) -> Dict[str, Any]:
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
        gen_cfg: Dict[str, Any] = {
            "temperature": self.temperature,
            "maxOutputTokens": self.max_tokens,
        }
        if include_thinking:
            t_cfg = self._thinking_config()
            if t_cfg:
                gen_cfg["thinkingConfig"] = t_cfg
        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}
        if use_grounding:
            payload["tools"] = [{"google_search": {}}]
        return payload

    def stream_events(
        self,
        messages: List[Dict[str, Any]],
        use_grounding: bool = False,
        emit_links: bool = True,
    ) -> Iterator[Tuple[str, Any]]:
        self.last_usage = {"prompt_tokens": 0, "completion_tokens": 0}
        url = self.STREAM_ENDPOINT.format(model=self.model)
        configs = (
            [(True, True), (False, True), (False, False)]
            if use_grounding
            else [(False, True), (False, False)]
        )
        for ground_flag, thinking_flag in configs:
            payload = self._build_payload(messages, ground_flag, include_thinking=thinking_flag)
            collected_links: List[str] = []
            collected_items: List[Dict[str, str]] = []
            emitted_any = False
            with _post_json(url, headers=self._headers(), payload=payload, params={"alt": "sse"}, stream=True) as resp:
                if resp.status_code == 400 and (ground_flag or thinking_flag):
                    if hasattr(resp, "read"):
                        resp.read()
                    continue
                _check(resp, self.LABEL)
                for chunk in _sse_json(resp):
                    um = chunk.get("usageMetadata")
                    if isinstance(um, dict):
                        self.last_usage["prompt_tokens"] = int(
                            um.get("promptTokenCount") or self.last_usage["prompt_tokens"]
                        )
                        self.last_usage["completion_tokens"] = int(
                            um.get("candidatesTokenCount") or self.last_usage["completion_tokens"]
                        )
                    cands = chunk.get("candidates") or []
                    if not cands or not isinstance(cands[0], dict):
                        continue
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    for p in parts:
                        if not isinstance(p, dict):
                            continue
                        txt = p.get("text")
                        if not txt:
                            continue
                        if p.get("thought"):
                            yield ("thought", txt)
                        else:
                            emitted_any = True
                            yield ("text", txt)
                    gc = (cands[0].get("groundingMetadata") or {}).get("groundingChunks") or []
                    for item in gc:
                        web = item.get("web") or {}
                        uri = web.get("uri")
                        title = web.get("title") or uri
                        if uri:
                            entry = f"- [{title}]({uri})"
                            if entry not in collected_links:
                                collected_links.append(entry)
                                collected_items.append({"title": str(title), "url": str(uri)})
            if collected_items:
                yield ("grounding_sources", collected_items)
            if emit_links and collected_links:
                yield ("text", "\n\n---\n**Nguồn tham khảo:**\n" + "\n".join(collected_links[:3]))
            if emitted_any or not ground_flag:
                return


_PROVIDERS: Dict[str, Tuple[type, str]] = {
    "groq": (GroqClient, GROQ_MODEL_2),
    "nvidia": (NvidiaClient, NVIDIA_MODEL_1),
    "gemini": (GeminiClient, GEMINI_MODEL_1),
    "openrouter": (OpenRouterClient, OPENROUTER_FREE_AUTO),
}

_KEYS = {
    "gemini": lambda: bool(config.get_provider_keys("gemini")),
    "groq": lambda: bool(config.get_provider_keys("groq")),
    "nvidia": lambda: bool(config.get_provider_keys("nvidia")),
    "openrouter": lambda: bool(config.get_provider_keys("openrouter")),
}


def get_model_options() -> Dict[str, str]:
    opts = model_router.get_model_options()
    return opts or dict(MODEL_OPTIONS)


def _normalize_model_target(model_name: str | None) -> str:
    raw = (model_name or "").strip()
    if not raw:
        return DEFAULT_MODEL
    if raw == AUTO_MODEL_ID or raw.lower() == "auto":
        return AUTO_MODEL_ID
    opts = get_model_options()
    if raw in opts:
        return opts[raw]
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
    target = _normalize_model_target(model_name)
    if target == AUTO_MODEL_ID:
        return any(fn() for fn in _KEYS.values())
    return bool(_KEYS.get(target.split(":", 1)[0], lambda: False)())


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


def _safe_extract_doc(f: Any, max_chars: int) -> Dict[str, Any]:
    if extract_text_from_uploaded_file is None:
        return {"ok": False, "error": "Chưa nạp được modules.doc_reader"}
    try:
        try:
            raw_res = extract_text_from_uploaded_file(f, max_chars=max_chars)
        except TypeError:
            raw_res = extract_text_from_uploaded_file(f)
        if isinstance(raw_res, dict):
            res = dict(raw_res)
            if res.get("ok") and isinstance(res.get("text"), str) and max_chars > 0:
                res["text"] = res["text"][:max_chars]
            return res
        if isinstance(raw_res, str):
            txt = raw_res[:max_chars] if max_chars > 0 else raw_res
            return {"ok": bool(txt.strip()), "text": txt}
        return {"ok": False, "error": "Định dạng trả về từ doc_reader không hợp lệ"}
    except Exception as exc:
        log.warning("Lỗi khi đọc tệp đính kèm (%s): %s", getattr(f, "name", "file"), exc)
        return {"ok": False, "error": f"Lỗi đọc tệp ({type(exc).__name__}): {exc}"}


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
            res = _safe_extract_doc(f, max_chars=budget)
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


_COMPLEX_QUERY_RE = re.compile(
    r"```|def\s+\w+|class\s+\w+|SELECT\s+.+FROM|traceback|exception|debug|tối ưu|kiến trúc|phân tích"
    r"|chứng minh|giải thích chi tiết|so sánh|kế hoạch|báo cáo|tiểu luận|hợp đồng|lập luận|tại sao"
    r"|word|docx|thuật toán|hệ thống|chiến lược",
    re.IGNORECASE,
)


def _is_complex_query(text: str) -> bool:
    t = (text or "").strip()
    return len(t) >= 220 or bool(_COMPLEX_QUERY_RE.search(t))


def get_provider_status() -> List[Dict[str, Any]]:
    """Trả về trạng thái sẵn sàng & cooldown của 4 nhà AI miễn phí + Search API."""
    with _STATE_LOCK:
        cd_snapshot = dict(_COOLDOWN)
    now = time.monotonic()
    items: List[Dict[str, Any]] = []
    active_models = model_router.list_models(enabled_only=True)
    by_provider: Dict[str, List[str]] = {"groq": [], "nvidia": [], "gemini": [], "openrouter": []}
    for m in active_models:
        p = str(m.get("provider") or "").lower()
        if p in by_provider:
            by_provider[p].append(str(m.get("model") or ""))

    def _prov_desc(prov: str, fallback: str) -> str:
        mods = by_provider.get(prov) or [fallback]
        key_count = len(config.get_provider_keys(prov))
        joined = " / ".join(mods)
        if key_count > 1:
            suffix = (
                f" ({key_count} key — chỉ tăng quota nếu khác project)"
                if prov == "gemini"
                else f" ({key_count} key)"
            )
            return joined + suffix
        return joined

    specs = [
        ("Groq", f"groq:{GROQ_MODEL_2}", "groq", _prov_desc("groq", f"{GROQ_MODEL_2} / {GROQ_MODEL_1}")),
        ("NVIDIA NIM", f"nvidia:{NVIDIA_MODEL_1}", "nvidia", _prov_desc("nvidia", f"{NVIDIA_MODEL_1} / {NVIDIA_MODEL_2}")),
        ("Gemini", f"gemini:{GEMINI_MODEL_1}", "gemini", _prov_desc("gemini", GEMINI_MODEL_1)),
        ("OpenRouter", f"openrouter:{OPENROUTER_FREE_AUTO}", "openrouter", _prov_desc("openrouter", OPENROUTER_FREE_AUTO)),
    ]
    for label, target, prov, models_desc in specs:
        has_k = bool(_KEYS[prov]())
        wait_sec = max(0, int(cd_snapshot.get(target, 0.0) - now))
        items.append({
            "name": label,
            "provider": prov,
            "configured": has_k,
            "cooldown_s": wait_sec,
            "models": models_desc,
        })
    has_tavily = bool(_get_secret("TAVILY_API_KEY", TAVILY_API_KEY))
    has_langsearch = bool(_get_secret("LANGSEARCH_API_KEY", LANGSEARCH_API_KEY))
    has_serp = bool(_get_secret("SERPAPI_KEY"))
    search_sources = [
        s
        for cond, s in ((has_tavily, "Tavily"), (has_langsearch, "LangSearch"), (has_serp, "SerpAPI"))
        if cond
    ]
    search_sources.extend(["Google News", "Wikipedia", "DuckDuckGo"])
    items.append({
        "name": "Web Search",
        "provider": "search",
        "configured": True,
        "cooldown_s": 0,
        "models": " + ".join(search_sources),
    })
    cf_tok, cf_acc, cf_url = config.get_cloudflare_image_credentials()
    cf_ready = bool(cf_tok and (cf_acc or cf_url))
    items.append({
        "name": "Cloudflare Images",
        "provider": "cloudflare",
        "configured": bool(cf_tok),
        "cooldown_s": 0,
        "models": (
            config.CLOUDFLARE_IMAGE_MODEL
            if cf_ready
            else (
                "Đã có token · thiếu CLOUDFLARE_ACCOUNT_ID (sẽ thử tự tra cứu)"
                if cf_tok
                else "Chưa gắn CLOUDFLARE_API_TOKEN"
            )
        ),
    })
    has_yt = bool(config.get_youtube_api_key())
    items.append({
        "name": "YouTube Data API v3",
        "provider": "youtube",
        "configured": has_yt,
        "cooldown_s": 0,
        "models": "Đã cấu hình (ngày xuất bản, lượt xem, lượt thích xác thực)" if has_yt else "Fallback công khai (chưa gắn YOUTUBE_API_KEY)",
    })
    return items


def format_target_label(target: str) -> str:
    if not target:
        return "VTUS AI"
    spec = model_router.get_model_spec(target)
    if spec and spec.get("label"):
        return str(spec["label"])
    for label, val in MODEL_OPTIONS.items():
        if val == target:
            return label
    prov, _, mod = target.partition(":")
    return f"{prov.capitalize()}: {mod}" if mod else target


def _has_only_image_media(media_parts: List[Dict[str, Any]] | None) -> bool:
    if not media_parts:
        return False
    return all(str(p.get("mime_type", "")).startswith("image/") for p in media_parts if isinstance(p, dict))


def _resolve_candidates(
    primary: str,
    want_web: bool = False,
    media_parts: List[Dict[str, Any]] | None = None,
    reasoning_mode: str = "balanced",
    has_preloaded_search: bool = False,
    is_complex: bool = False,
    query_text: str = "",
    strict_manual: bool = False,
) -> List[str]:
    has_img = bool(
        media_parts and any(str(p.get("mime_type", "")).startswith("image/") for p in media_parts if isinstance(p, dict))
    )
    has_pdf = bool(
        media_parts and any(str(p.get("mime_type", "")) == "application/pdf" for p in media_parts if isinstance(p, dict))
    )
    task = model_router.classify_task(
        query_text or ("complex" if is_complex else ""),
        has_media=bool(media_parts),
        has_image=has_img,
        has_pdf=has_pdf,
    )
    if is_complex and task.complexity_score < 0.7:
        task.complexity_score = 0.75

    with _STATE_LOCK:
        cd_snapshot = dict(_COOLDOWN)

    return model_router.select_candidates(
        primary=primary,
        task=task,
        reasoning_mode=reasoning_mode,
        want_web=want_web,
        has_preloaded_search=has_preloaded_search,
        media_parts=media_parts,
        key_checkers=_KEYS,
        cooldowns=cd_snapshot,
        allow_cross_provider=ALLOW_CROSS_PROVIDER_FALLBACK,
        prefer_gemini_grounding=PREFER_GEMINI_GOOGLE_SEARCH,
        strict_manual=strict_manual,
    )


def _should_retry_transient(status: int | None, retry_after: float | None, *, is_manual: bool = False) -> float:
    """Trả về số giây chờ retry nếu lỗi tạm thời đáng thử lại ngay, ngược lại 0."""
    if status in (502, 503, 504):
        return 1.2 if is_manual else 0.6
    max_wait = 5.0 if is_manual else 2.0
    if status == 429 and retry_after is not None and 0 < retry_after <= max_wait:
        return retry_after
    if is_manual and status == 429 and retry_after is None:
        return 2.0
    return 0.0


def stream_reply_events(
    prompt: str,
    history: List[Dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL,
    system_instruction: str = "",
    temperature: float = 0.7,
    media_parts: List[Dict[str, Any]] | None = None,
    use_grounding: bool = False,
    reasoning_effort: str = "medium",
    max_tokens: int | None = None,
    allow_auto_web: bool | None = None,
    max_source_links: int = 3,
    include_sources: bool = True,
) -> Iterator[Tuple[str, Any]]:
    cleaned = (prompt or "").strip()
    if not cleaned and not media_parts:
        yield ("text", "Bạn chưa nhập nội dung câu hỏi.")
        return

    clean_q, doc_ctx = _split_attached_docs(cleaned)
    has_preloaded_search = _SEARCH_HEADER in (system_instruction or "")
    auto_web_allowed = True if allow_auto_web is None else bool(allow_auto_web)
    want_web = bool(
        use_grounding
        or (auto_web_allowed and not media_parts and not has_preloaded_search and needs_web(clean_q))
    )
    should_emit_links = bool(include_sources and not user_forbids_links(clean_q))
    extra_links: List[str] = []
    effective_sys = system_instruction

    primary = _normalize_model_target(model_name)
    is_manual_strict = primary != AUTO_MODEL_ID
    reasoning_mode = "fast" if reasoning_effort == "low" else ("deep" if reasoning_effort == "high" else "balanced")
    candidates = _resolve_candidates(
        primary=primary,
        want_web=want_web,
        media_parts=media_parts,
        reasoning_mode=reasoning_mode,
        has_preloaded_search=has_preloaded_search,
        is_complex=_is_complex_query(clean_q) or bool(doc_ctx),
        query_text=clean_q,
        strict_manual=is_manual_strict,
    )

    if is_manual_strict:
        m_prov = primary.split(":", 1)[0]
        if not _KEYS.get(m_prov, lambda: False)():
            raise RuntimeError(
                f"Model đã chọn ({format_target_label(primary)}) chưa có API key cho nhà cung cấp '{m_prov}'. "
                "Vui lòng gắn key hoặc chuyển sang chế độ 'Auto (Thông minh)'."
            )

    tavily_loaded = has_preloaded_search
    last_exc: Exception | None = None
    max_retries = 3 if is_manual_strict else 2

    for target in candidates:
        provider, _, mod_id = target.partition(":")
        if not _KEYS.get(provider, lambda: False)():
            continue

        use_gemini_google = bool(want_web and provider == "gemini" and not has_preloaded_search)
        if use_gemini_google:
            run_sys = _strip_search_block(effective_sys)
        else:
            if want_web and not tavily_loaded:
                search_ctx, extra_links = web_search(clean_q, max_results=max(3, max_source_links))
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
        prov_keys = config.get_provider_keys(provider)
        raw_keys: List[str | None] = list(prov_keys) if prov_keys else [None]
        now_ts = time.monotonic()
        with _STATE_LOCK:
            keys = (
                raw_keys
                if is_manual_strict
                else [
                    k for k in raw_keys
                    if _KEY_COOLDOWN.get(f"{target}:{hash(k)}", 0.0) <= now_ts
                ] or raw_keys
            )

        target_had_error_cd = 0.0
        for k in keys:
            for retry_attempt in range(max_retries):
                client = cls(
                    model=mod_id or default_m,
                    temperature=temperature,
                    api_key=k,
                    max_tokens=max_tokens or MAX_OUTPUT_TOKENS,
                    reasoning_effort=reasoning_effort,
                )
                emitted_text = False
                tail_buf = ""
                grounding_items: List[Dict[str, str]] = []
                call_started = time.monotonic()
                ttft_ms: float | None = None
                try:
                    yield ("model", target)
                    if provider == "gemini":
                        ev_iter = client.stream_events(
                            messages,
                            use_grounding=use_gemini_google,
                            emit_links=False,
                        )
                    else:
                        ev_iter = client.stream_events(messages, use_grounding=use_gemini_google)

                    for kind, chunk in ev_iter:
                        if not chunk:
                            continue
                        if kind == "grounding_sources" and isinstance(chunk, list):
                            grounding_items.extend(chunk)
                        elif kind == "thought":
                            yield ("thought", chunk)
                        elif kind == "text":
                            if not emitted_text:
                                ttft_ms = (time.monotonic() - call_started) * 1000.0
                            emitted_text = True
                            tail_buf += chunk
                            yield ("text", chunk)
                    if emitted_text:
                        total_ms = (time.monotonic() - call_started) * 1000.0
                        with _STATE_LOCK:
                            _COOLDOWN.pop(target, None)
                            _KEY_COOLDOWN.pop(f"{target}:{hash(k)}", None)
                        model_router.record_call_result(
                            target,
                            provider,
                            ok=True,
                            latency_ms=total_ms,
                            ttft_ms=ttft_ms,
                            prompt_tokens=client.last_usage.get("prompt_tokens", 0),
                            completion_tokens=client.last_usage.get("completion_tokens", 0),
                        )
                        if grounding_items:
                            yield ("grounding_sources", grounding_items[:max_source_links])
                        if should_emit_links and max_source_links > 0 and "**Nguồn tham khảo:**" not in tail_buf:
                            if use_gemini_google and grounding_items:
                                g_links = [
                                    f"- [{g['title']}]({g['url']})"
                                    for g in grounding_items[:max_source_links]
                                    if g.get("url")
                                ]
                                if g_links:
                                    yield ("text", "\n\n---\n**Nguồn tham khảo:**\n" + "\n".join(g_links))
                            elif not use_gemini_google and extra_links:
                                yield (
                                    "text",
                                    "\n\n---\n**Nguồn tham khảo:**\n" + "\n".join(extra_links[:max_source_links]),
                                )
                        return
                    # Stream kết thúc nhưng không có nội dung text
                    total_ms = (time.monotonic() - call_started) * 1000.0
                    model_router.record_call_result(
                        target,
                        provider,
                        ok=False,
                        latency_ms=total_ms,
                        error="Empty response stream",
                    )
                    break
                except Exception as exc:
                    total_ms = (time.monotonic() - call_started) * 1000.0
                    status = getattr(exc, "status", None)
                    retry_after = getattr(exc, "retry_after", None)
                    safe_msg = _safe_error_text(str(exc))

                    if emitted_text:
                        model_router.record_call_result(
                            target,
                            provider,
                            ok=False,
                            latency_ms=total_ms,
                            ttft_ms=ttft_ms,
                            status_code=status,
                            error=safe_msg,
                        )
                        raise LLMError(f"[Bị ngắt giữa chừng] {safe_msg}", status=status) from exc

                    wait_s = (
                        _should_retry_transient(status, retry_after, is_manual=is_manual_strict)
                        if retry_attempt < max_retries - 1
                        else 0.0
                    )
                    if wait_s > 0:
                        time.sleep(wait_s)
                        continue

                    model_router.record_call_result(
                        target,
                        provider,
                        ok=False,
                        latency_ms=total_ms,
                        status_code=status,
                        error=safe_msg,
                    )
                    shared_store.log_event(
                        level="WARN" if status == 429 else "ERROR",
                        category="model_error" if is_manual_strict else "model_failover",
                        provider=provider,
                        model=mod_id or default_m,
                        message=(
                            f"Model thủ công {target} lỗi (status={status}), KHÔNG tự đổi model: {safe_msg}"
                            if is_manual_strict
                            else f"Model {target} lỗi (status={status}), chuyển dự phòng: {safe_msg}"
                        ),
                    )
                    last_exc = LLMError(safe_msg, status=status, retry_after=retry_after)
                    if not is_manual_strict:
                        if status == 429:
                            cd = retry_after or 60.0
                            with _STATE_LOCK:
                                _KEY_COOLDOWN[f"{target}:{hash(k)}"] = time.monotonic() + cd
                            target_had_error_cd = max(target_had_error_cd, cd)
                        elif status in (401, 403, 404, 410):
                            with _STATE_LOCK:
                                _KEY_COOLDOWN[f"{target}:{hash(k)}"] = time.monotonic() + 180.0
                            target_had_error_cd = max(target_had_error_cd, 180.0)
                    break

        if target_had_error_cd > 0 and not is_manual_strict:
            with _STATE_LOCK:
                _COOLDOWN[target] = time.monotonic() + target_had_error_cd

    if is_manual_strict:
        raise RuntimeError(
            _safe_error_text(
                f"Model đã chọn ({format_target_label(primary)}) chưa trả lời được sau khi chờ thử lại "
                f"(không tự ý đổi model khác): {last_exc or 'Không có phản hồi'}"
            )
        )
    raise RuntimeError(_safe_error_text(f"Không gọi được model nào: {last_exc or 'Thiếu API key'}"))


def stream_reply(
    prompt: str,
    history: List[Dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL,
    system_instruction: str = "",
    temperature: float = 0.7,
    media_parts: List[Dict[str, Any]] | None = None,
    use_grounding: bool = False,
    reasoning_effort: str = "medium",
) -> Iterator[str]:
    for kind, payload in stream_reply_events(
        prompt=prompt,
        history=history,
        model_name=model_name,
        system_instruction=system_instruction,
        temperature=temperature,
        media_parts=media_parts,
        use_grounding=use_grounding,
        reasoning_effort=reasoning_effort,
    ):
        if kind == "text":
            yield str(payload)


def generate_reply_with_meta(
    prompt: str,
    history: List[Dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL,
    system_instruction: str = "",
    temperature: float = 0.7,
    media_parts: List[Dict[str, Any]] | None = None,
    reasoning_effort: str = "medium",
    max_tokens: int | None = None,
    allow_auto_web: bool = False,
    include_sources: bool = False,
) -> Tuple[str, str]:
    chunks: List[str] = []
    used_model = model_name
    for kind, payload in stream_reply_events(
        prompt=prompt,
        history=history,
        model_name=model_name,
        system_instruction=system_instruction,
        temperature=temperature,
        media_parts=media_parts,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
        allow_auto_web=allow_auto_web,
        include_sources=include_sources,
    ):
        if kind == "model":
            used_model = str(payload)
        elif kind == "text":
            chunks.append(str(payload))
    return "".join(chunks), used_model


def generate_reply(
    prompt: str,
    history: List[Dict[str, Any]] | None = None,
    model_name: str = DEFAULT_MODEL,
    system_instruction: str = "",
    temperature: float = 0.7,
    media_parts: List[Dict[str, Any]] | None = None,
    reasoning_effort: str = "medium",
    max_tokens: int | None = None,
) -> str:
    text, _ = generate_reply_with_meta(
        prompt=prompt,
        history=history,
        model_name=model_name,
        system_instruction=system_instruction,
        temperature=temperature,
        media_parts=media_parts,
        reasoning_effort=reasoning_effort,
        max_tokens=max_tokens,
    )
    return text


def call_fast_json_or_text(
    prompt: str,
    system_instruction: str = "",
    temperature: float = 0.2,
    max_tokens: int = 400,
    preferred_models: Tuple[str, ...] | None = None,
) -> str:
    targets = preferred_models or (
        f"groq:{GROQ_MODEL_2}",
        f"nvidia:{NVIDIA_MODEL_1}",
        f"gemini:{GEMINI_MODEL_1}",
        f"openrouter:{OPENROUTER_FREE_AUTO}",
    )
    now = time.monotonic()
    with _STATE_LOCK:
        ordered = [t for t in targets if _COOLDOWN.get(t, 0.0) <= now]
    for target in ordered:
        provider, _, mod_id = target.partition(":")
        if not _KEYS.get(provider, lambda: False)():
            continue
        cls, default_m = _PROVIDERS[provider]
        key = (_get_gemini_keys() or [GEMINI_API_KEY])[0] if provider == "gemini" else None
        client = cls(
            model=mod_id or default_m,
            temperature=temperature,
            api_key=key,
            max_tokens=max_tokens,
            reasoning_effort="low",
        )
        msgs = build_prompt(prompt, history=None, system_instruction=system_instruction)
        started = time.monotonic()
        try:
            out = client.generate(msgs, use_grounding=False).strip()
            total_ms = (time.monotonic() - started) * 1000.0
            if out:
                model_router.record_call_result(
                    target,
                    provider,
                    ok=True,
                    latency_ms=total_ms,
                    prompt_tokens=client.last_usage.get("prompt_tokens", 0),
                    completion_tokens=client.last_usage.get("completion_tokens", 0),
                )
                return out
        except Exception as exc:
            total_ms = (time.monotonic() - started) * 1000.0
            status = getattr(exc, "status", None)
            model_router.record_call_result(
                target,
                provider,
                ok=False,
                latency_ms=total_ms,
                status_code=status,
                error=_safe_error_text(str(exc)),
            )
            if status == 429:
                with _STATE_LOCK:
                    _COOLDOWN[target] = time.monotonic() + (getattr(exc, "retry_after", None) or 60.0)
            continue
    return ""
