from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse
import warnings
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
try:
    from ddgs import DDGS
except ImportError:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        from duckduckgo_search import DDGS
import requests

from modules import source_verifier, system_clock
from modules.security import validate_outbound_url

_SEARCH_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_TTL_NEWS_S = 180.0
_CACHE_TTL_EVERGREEN_S = 1800.0

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from dotenv import load_dotenv

    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
except ImportError:
    pass

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}

_CURRENCY_NOISE_RE = re.compile(
    r"tỷ giá|tỉ giá|ngoại tệ|chuyển đổi tiền tệ|currency converter|vietcombank|bidv",
    re.IGNORECASE,
)

_VI_DIACRITICS_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)

_URL_RE = re.compile(r"https?://[^\s<>\]\)\"']+", re.IGNORECASE)

_VN_TRUSTED_DOMAINS: list[str] = [
    "vnexpress.net", "tuoitre.vn", "thanhnien.vn", "dantri.com.vn",
    "vietnamnet.vn", "laodong.vn", "nld.com.vn", "baochinhphu.vn",
    "nhandan.vn", "qdnd.vn", "vtv.vn", "vov.vn", "24h.com.vn",
    "cafef.vn", "vneconomy.vn", "vietstock.vn", "tinnhanhchungkhoan.vn",
    "nguoiquansat.vn", "baodautu.vn",
    "bongdaplus.vn", "thethao247.vn", "bongda24h.vn", "webthethao.vn", "vff.org.vn",
    "petrolimex.com.vn", "pvoil.com.vn", "sjc.com.vn",
    "thuvienphapluat.vn", "vi.wikipedia.org",
]

_EXCLUDED_SOCIAL_DOMAINS: list[str] = [
    "instagram.com", "facebook.com", "tiktok.com",
    "threads.net", "x.com", "twitter.com",
]

_CREDIBLE_DOMAIN_HINTS = (
    ".gov.vn", ".edu.vn", "baochinhphu.vn", "thuvienphapluat.vn", "nhandan.vn", "qdnd.vn",
    "vnexpress.net", "tuoitre.vn", "thanhnien.vn", "dantri.com.vn", "vietnamnet.vn", "vtv.vn", "vov.vn",
    "cafef.vn", "vneconomy.vn", "vietstock.vn", "tinnhanhchungkhoan.vn", "baodautu.vn",
    "bongdaplus.vn", "thethao247.vn", "bongda24h.vn", "webthethao.vn", "vff.org.vn",
    "espn.com", "skysports.com", "goal.com", "flashscore.com", "sofascore.com", "livescore.com", "transfermarkt.com",
    "bloomberg.com", "cnbc.com", "investing.com", "coindesk.com", "apnews.com",
    "wikipedia.org", "github.com",
    "docs.python.org", "docs.streamlit.io", "arxiv.org",
    "reuters.com", "bbc.com",
    "lmarena.ai", "lmsys.org", "artificialanalysis.ai",
    "openai.com", "anthropic.com", "deepmind.google", "ai.google.dev",
    "x.ai", "groq.com", "huggingface.co", "deepseek.com", "developers.cloudflare.com",
)

_SPORTS_QUERY_RE = re.compile(
    r"\b(?:bóng đá|lịch thi đấu|kết quả|tỷ số|tỉ số|bảng xếp hạng|bxh|ghi bàn|vòng đấu|trực tiếp|highlight"
    r"|chuyển nhượng|ngoại hạng anh|premier league|champions league|c1|europa league|la liga|serie a"
    r"|bundesliga|ligue 1|v-?league|aff cup|asean cup|sea games|world cup|euro|u23|đội tuyển việt nam"
    r"|arsenal|liverpool|man city|man utd|manchester|chelsea|tottenham|real madrid|barcelona|barca|bayern|psg"
    r"|inter milan|ac milan|juventus|messi|ronaldo|mbappe|haaland|football|soccer|score|fixture|standings)\b",
    re.IGNORECASE,
)

_NEWS_VOLATILITY_RE = re.compile(
    r"\b(?:thời sự|tin tức|tin nóng|biến động|diễn biến|vừa xảy ra|mới xảy ra|chuyện gì|chiến sự|xung đột"
    r"|bầu cử|chính sách|bão|lũ|động đất|thiên tai|chứng khoán|cổ phiếu|vn-?index|crypto|bitcoin|btc|eth"
    r"|giá vàng|sjc|pnj|doji|giá xăng|giá dầu|tỷ giá|tỉ giá|lãi suất|ngân hàng|lạm phát|fed)\b",
    re.IGNORECASE,
)

_GLOBAL_TECH_QUERY_RE = re.compile(
    r"\b(?:ai|llm|gpt|chatgpt|gemini|claude|grok|deepseek|llama|qwen|mistral|nvidia|groq|openrouter"
    r"|benchmark|leaderboard|lmarena|lmsys|artificial\s*analysis|mô hình|model|mạnh nhất|frontier"
    r"|api|sdk|python|streamlit|cloudflare|flux|stable\s*diffusion|release|changelog)\b",
    re.IGNORECASE,
)

# ======================================================================
# PHÁT HIỆN Ý ĐỊNH THỜI GIAN & XỬ LÝ NGÀY THÁNG
# ======================================================================

_TIME_INTENT_PATTERNS: dict[str, list[str]] = {
    "day": [
        r"\bhôm nay\b", r"\bhôm qua\b", r"\btối qua\b", r"\bđêm qua\b", r"\brạng sáng\b",
        r"\bsáng qua\b", r"\bngày mai\b", r"\btối nay\b", r"\bsáng nay\b", r"\bchiều nay\b",
        r"\bđêm nay\b", r"\bvừa xong\b", r"\bvừa xảy ra\b", r"\bmới xảy ra\b", r"\btrực tiếp\b",
        r"\btỷ số\b", r"\btỉ số\b", r"\bbây giờ\b",
        r"\btoday\b", r"\byesterday\b", r"\btonight\b", r"\blive score\b", r"\bbreaking\b",
    ],
    "week": [
        r"\btuần này\b", r"\btuần trước\b", r"\btuần qua\b", r"\bvòng đấu\b",
        r"\b7 ngày qua\b", r"\bbiến động\b", r"\bdiễn biến\b", r"\bthời sự\b",
        r"\bchuyển nhượng\b", r"\bbảng xếp hạng\b", r"\bbxh\b",
        r"\bthis week\b", r"\blast week\b",
    ],
    "month": [
        r"\btháng này\b", r"\btháng trước\b", r"\btháng qua\b",
        r"\b30 ngày qua\b", r"\bthis month\b", r"\blast month\b",
    ],
    "year": [
        r"\bnăm nay\b", r"\bnăm ngoái\b", r"\bnăm qua\b",
        r"\bthis year\b", r"\blast year\b",
    ],
}

_TIME_INTENT_STRONG = re.compile(
    r"\bhôm nay\b|\bhôm qua\b|\bngày mai\b|\btoday\b|\byesterday\b"
    r"|\btuần này\b|\btháng này\b|\bnăm nay\b|\bmới nhất\b|\bgần đây\b"
    r"|\bhiện tại\b|\bhiện nay\b|\bđang diễn ra\b|\bsắp tới\b"
    r"|\blatest\b|\bcurrent\b|\bjust now\b|\bthis week\b|\blast week\b"
    r"|\bthis month\b|\blast month\b",
    re.IGNORECASE,
)


def detect_time_range(query: str) -> str | None:
    """
    Phát hiện ý định thời gian trong câu hỏi.
    Trả về: 'day' | 'week' | 'month' | 'year' | None
    """
    q = (query or "").lower()
    if not q:
        return None
    for label, patterns in _TIME_INTENT_PATTERNS.items():
        for pat in patterns:
            if re.search(pat, q, re.IGNORECASE):
                return label
    if _TIME_INTENT_STRONG.search(q):
        # Với câu hỏi xếp hạng công nghệ/AI ("AI mạnh nhất hiện nay", "model mới nhất"),
        # mở rộng khung 30 ngày ('month') để không bỏ sót bảng xếp hạng & phát hành lớn trong tháng.
        if _GLOBAL_TECH_QUERY_RE.search(q):
            return "month"
        return "week"
    return None


def _parse_published_date(raw: str) -> datetime | None:
    """Chuẩn hóa chuỗi ngày xuất bản về datetime UTC. Trả về None nếu không parse được."""
    if not raw:
        return None
    raw = str(raw).strip()
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
    except Exception:
        pass
    candidates = [raw]
    if len(raw) > 25:
        candidates.append(raw[:25])
    for cand in candidates:
        for fmt in (
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
            "%d/%m/%Y",
            "%d-%m-%Y",
        ):
            try:
                dt = datetime.strptime(cand, fmt)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc)
            except Exception:
                continue
    return None


def _recency_badge(published_date: str) -> str:
    """Tạo badge emoji thể hiện độ mới — giúp LLM 'thấy' ngay nguồn nào mới/cũ."""
    if not published_date:
        return "⚪ KHÔNG RÕ NGÀY"
    pub = _parse_published_date(published_date)
    if pub is None:
        return "⚪ KHÔNG RÕ NGÀY"
    try:
        now = datetime.now(timezone.utc)
        age = now - pub
    except Exception:
        return "⚪ KHÔNG RÕ NGÀY"
    hours = age.total_seconds() / 3600.0
    if hours < 0:
        return "🟢 MỚI (vừa xong)"
    if hours < 24:
        return f"🟢 MỚI (cách đây {max(1, int(hours))} giờ)"
    days = hours / 24.0
    if days < 7:
        return f"🟡 TRONG TUẦN (cách đây {int(days)} ngày)"
    if days < 30:
        return f"🟠 TRONG THÁNG (cách đây {int(days)} ngày)"
    if days < 365:
        return f"🔴 CŨ ({int(days / 30)} tháng trước)"
    return f"⛔ RẤT CŨ ({int(days / 365)} năm trước)"


def _filter_by_recency(
    items: list[dict[str, Any]],
    time_range: str | None,
) -> list[dict[str, Any]]:
    """Loại bỏ các bài quá cũ so với ý định thời gian. Không bao giờ trả về rỗng."""
    if not time_range:
        return items
    now = datetime.now(timezone.utc)
    max_age = {
        "day": timedelta(days=2),
        "week": timedelta(days=10),
        "month": timedelta(days=40),
        "year": timedelta(days=400),
    }.get(time_range)
    if not max_age:
        return items
    kept: list[dict[str, Any]] = []
    for it in items:
        pub = _parse_published_date(str(it.get("published_date") or ""))
        if pub is None:
            kept.append(it)
        elif now - pub <= max_age:
            kept.append(it)
    return kept or items


def _get_secret(key: str) -> str:
    val = (os.getenv(key) or "").strip()
    if val:
        return val
    try:
        import streamlit as st  # type: ignore
        if hasattr(st, "secrets") and key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass
    return ""


def _get_tavily_key() -> str:
    return _get_secret("TAVILY_API_KEY")


def _get_langsearch_key() -> str:
    return _get_secret("LANGSEARCH_API_KEY")


def clean_text(text: str, max_chars: int = 1200) -> str:
    """Làm sạch khoảng trắng thừa và giới hạn độ dài để không làm quá tải AI."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) > max_chars:
        cut = cleaned[:max_chars]
        return (cut.rsplit(" ", 1)[0] if " " in cut else cut) + "..."
    return cleaned


def extract_urls(text: str, limit: int = 3) -> list[str]:
    """Trích xuất các URL hợp lệ từ câu hỏi của người dùng."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.findall(text or ""):
        url = match.rstrip(".,;:!?)")
        norm = _normalize_url(url)
        if url.startswith(("http://", "https://")) and norm not in seen:
            seen.add(norm)
            found.append(url)
            if len(found) >= limit:
                break
    return found


def _normalize_url(url: str) -> str:
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(url.strip())
        query_pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
        filtered = [
            (k, v) for k, v in query_pairs
            if not k.lower().startswith("utm_")
            and k.lower() not in ("fbclid", "gclid", "ref")
        ]
        clean_query = urllib.parse.urlencode(filtered)
        path = parsed.path.rstrip("/") or "/"
        return urllib.parse.urlunsplit(
            (parsed.scheme.lower(), parsed.netloc.lower(), path, clean_query, "")
        )
    except Exception:
        return url.strip().lower().rstrip("/")


def is_vietnamese_query(query: str) -> bool:
    lower = (query or "").lower()
    return bool(_VI_DIACRITICS_RE.search(lower)) or any(
        w in lower
        for w in ("viet nam", "vietnam", "gia xang", "gia vang", "ty gia", "hom nay")
    )


def _extract_readable_html(html_text: str, max_chars: int = 2400) -> tuple[str, str]:
    """Trích xuất tiêu đề + nội dung chính từ HTML."""
    soup = BeautifulSoup(html_text, "html.parser")
    page_title = (
        clean_text(soup.title.get_text(" ", strip=True), max_chars=160)
        if soup.title else ""
    )
    for tag in soup([
        "script", "style", "nav", "footer", "header", "aside",
        "noscript", "svg", "form", "iframe",
    ]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    chunks: list[str] = []
    seen_lines: set[str] = set()
    for elem in root.find_all(["h1", "h2", "h3", "p", "li", "tr"], limit=140):
        if elem.name == "tr":
            cells = [clean_text(c.get_text(" ", strip=True), 120) for c in elem.find_all(["th", "td"])]
            line = " | ".join(c for c in cells if c)
        else:
            line = clean_text(elem.get_text(" ", strip=True), 420)
        if not line:
            continue
        if elem.name in ("p", "li") and len(line) < 28:
            continue
        if elem.name in ("h1", "h2", "h3"):
            line = f"## {line}"
        key = line.lower()
        if key in seen_lines:
            continue
        seen_lines.add(key)
        chunks.append(line)
        if sum(len(c) for c in chunks) >= max_chars + 300:
            break
    body = "\n".join(chunks)
    if len(body) > max_chars:
        body = body[:max_chars].rsplit(" ", 1)[0] + "..."
    return page_title, body


def _safe_http_get(url: str, timeout: int = 6, max_redirects: int = 3) -> requests.Response | None:
    """Thực hiện GET có kiểm tra SSRF ở từng bước redirect."""
    current_url = url
    for _ in range(max_redirects + 1):
        ok, _ = validate_outbound_url(current_url)
        if not ok:
            return None
        resp = requests.get(current_url, headers=HEADERS, timeout=timeout, allow_redirects=False)
        if resp.is_redirect or resp.is_permanent_redirect or resp.status_code in (301, 302, 303, 307, 308):
            loc = resp.headers.get("Location", "").strip()
            if not loc:
                return None
            current_url = urllib.parse.urljoin(current_url, loc)
            continue
        return resp
    return None


def _extract_meta_dates(html_text: str) -> tuple[str, str]:
    """Trích xuất ngày xuất bản / cập nhật từ meta tags chuẩn HTML (nếu có thật, không suy đoán)."""
    pub = ""
    upd = ""
    try:
        soup = BeautifulSoup(html_text, "html.parser")
        for attr, names in (
            ("property", ("article:published_time", "og:published_time", "article:modified_time", "og:updated_time")),
            ("name", ("pubdate", "publishdate", "date", "dc.date.issued", "lastmod", "revised")),
        ):
            for tag in soup.find_all("meta", attrs={attr: True}):
                key = str(tag.get(attr) or "").strip().lower()
                val = str(tag.get("content") or "").strip()
                if key in names and val:
                    norm = source_verifier.parse_strict_date(val)
                    if not norm:
                        continue
                    if "modified" in key or "updated" in key or "lastmod" in key or "revised" in key:
                        if not upd:
                            upd = norm
                    elif not pub:
                        pub = norm
    except Exception:
        pass
    return pub, upd


def fetch_url_content(url: str, timeout: int = 6, max_chars: int = 2400) -> dict[str, str]:
    """Đọc nội dung sạch từ một URL cụ thể (có kiểm tra chống SSRF và đọc meta dates)."""
    if not url or not url.startswith(("http://", "https://")):
        return {"url": url, "title": "", "content": "", "published_at": "", "updated_at": ""}
    if "news.google.com/rss/articles/" in url:
        return {"url": url, "title": "", "content": "", "published_at": "", "updated_at": ""}
    try:
        resp = _safe_http_get(url, timeout=timeout)
        if resp is None:
            return {"url": url, "title": "", "content": "", "published_at": "", "updated_at": ""}
        resp.raise_for_status()
        ctype = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in ctype and "application/xhtml" not in ctype:
            if "text/plain" in ctype or "application/json" in ctype:
                return {
                    "url": resp.url or url,
                    "title": url,
                    "content": clean_text(resp.text, max_chars=max_chars),
                    "published_at": "",
                    "updated_at": "",
                }
            return {"url": url, "title": "", "content": "", "published_at": "", "updated_at": ""}
        resp.encoding = resp.encoding or resp.apparent_encoding or "utf-8"
        title, content = _extract_readable_html(resp.text, max_chars=max_chars)
        pub_at, upd_at = _extract_meta_dates(resp.text)
        return {"url": resp.url or url, "title": title, "content": content, "published_at": pub_at, "updated_at": upd_at}
    except Exception:
        return {"url": url, "title": "", "content": "", "published_at": "", "updated_at": ""}


def fetch_page_snippet(url: str, timeout: int = 4, max_chars: int = 1000) -> str:
    res = fetch_url_content(url, timeout=timeout, max_chars=max_chars)
    return res.get("content", "")


def _refine_query(query: str) -> str:
    q = re.sub(r"\s+", " ", (query or "")).strip(" \t\r\n?!.")
    if re.search(r"\bsite\s*:\s*[\w.\-]+", q, re.IGNORECASE):
        return q
    lower = q.lower()
    if _SPORTS_QUERY_RE.search(q) or re.search(r"\b(?:mu|m\.u|mc|barca|đt\s*vn|đtqg)\b", lower):
        if re.search(r"\b(?:bóng đá|lịch thi đấu|kết quả|tỷ số|tỉ số|trận|bxh|vòng)\b", lower):
            q = re.sub(r"\b(?:mu|m\.u\.?)\b", "Manchester United", q, flags=re.IGNORECASE)
            q = re.sub(r"\bmc\b", "Manchester City", q, flags=re.IGNORECASE)
            q = re.sub(r"\bbarca\b", "Barcelona", q, flags=re.IGNORECASE)
            q = re.sub(r"\b(?:đt\s*vn|đtqg)\b", "đội tuyển Việt Nam", q, flags=re.IGNORECASE)
    if ("tỷ lệ sinh" in lower or "ti le sinh" in lower or "mức sinh" in lower) and "dân số" not in lower:
        q = f"{q} dân số Việt Nam"
    has_vn_hint = any(
        k in lower for k in (
            "việt nam", "viet nam", "vietnam", "tp.hcm", "hà nội",
            "sjc", "pvoil", "petrolimex", "vn-index", "v-league",
        )
    )
    if is_vietnamese_query(q) and not has_vn_hint and len(q) <= 100:
        if any(k in lower for k in ("giá vàng", "giá xăng", "giá điện", "tỷ giá", "thông tư", "nghị định", "luật", "thời tiết", "tin tức", "thời sự")):
            q = f"{q} Việt Nam"
    return q


def _filter_irrelevant(items: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    if _CURRENCY_NOISE_RE.search(query):
        return items
    out: list[dict[str, Any]] = []
    for item in items:
        combined = f"{item.get('title', '')} {item.get('href', '')} {item.get('body', '')}"
        if not _CURRENCY_NOISE_RE.search(combined):
            out.append(item)
    return out


# ======================================================================
# CÁC NHÀ CUNG CẤP TÌM KIẾM
# ======================================================================


def _tavily_search(
    query: str,
    max_results: int = 4,
    search_depth: str = "basic",
    prefer_vn_domains: bool = True,
    time_range: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Tìm kiếm qua Tavily API (ưu tiên số 1). Tắt include_answer để tránh tóm tắt sơ bộ gây sai lệch."""
    api_key = _get_tavily_key()
    if not api_key:
        return [], ""

    def _call(payload: dict[str, Any]) -> dict[str, Any]:
        resp = requests.post(
            "https://api.tavily.com/search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json() or {}

    is_news_intent = bool(time_range) or bool(_NEWS_VOLATILITY_RE.search(query)) or bool(_SPORTS_QUERY_RE.search(query)) or any(
        k in query.lower() for k in ("tin tức", "news", "trận đấu", "kết quả", "lịch thi đấu")
    )

    base: dict[str, Any] = {
        "query": query,
        "max_results": max_results + 2,
        "search_depth": search_depth,
        "include_answer": False,
    }
    if time_range:
        base["time_range"] = time_range
    if is_news_intent:
        base["topic"] = "news"

    try:
        data: dict[str, Any] = {}
        is_global_tech = bool(_GLOBAL_TECH_QUERY_RE.search(query))
        if prefer_vn_domains and is_vietnamese_query(query) and not is_global_tech:
            data = _call({**base, "include_domains": _VN_TRUSTED_DOMAINS})
        if not (data.get("results") or []):
            data = _call({**base, "exclude_domains": _EXCLUDED_SOCIAL_DOMAINS})

        raw_items = data.get("results") or []
        items: list[dict[str, Any]] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            candidate = {
                "title": str(entry.get("title") or "").strip(),
                "href": str(entry.get("url") or "").strip(),
                "body": str(entry.get("content") or "").strip(),
                "published_date": str(entry.get("published_date") or "").strip(),
                "source": "Tavily",
            }
            if (candidate["title"] or candidate["body"]) and _filter_irrelevant([candidate], query):
                items.append(candidate)
            if len(items) >= max_results:
                break
        return items, ""
    except Exception:
        return [], ""


def _langsearch_search(
    query: str,
    max_results: int = 4,
    deep_mode: bool = False,
    time_range: str | None = None,
) -> list[dict[str, Any]]:
    """Dự phòng tìm kiếm qua LangSearch API (ưu tiên số 2)."""
    api_key = _get_langsearch_key()
    if not api_key:
        return []
    try:
        payload: dict[str, Any] = {
            "query": query,
            "count": max(1, min(max_results + 2, 10)),
            "summary": True,
            "contents": {"text": bool(deep_mode)},
        }
        freshness_map = {
            "day": "oneDay",
            "week": "oneWeek",
            "month": "oneMonth",
            "year": "oneYear",
        }
        if time_range and time_range in freshness_map:
            payload["freshness"] = freshness_map[time_range]

        resp = requests.post(
            "https://api.langsearch.com/v1/web-search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json() or {}
        web_pages = (data.get("data") or {}).get("webPages") or {}
        raw_items = web_pages.get("value") or []
        items: list[dict[str, Any]] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            body_text = str(entry.get("summary") or entry.get("text") or entry.get("snippet") or "").strip()
            candidate = {
                "title": str(entry.get("name") or entry.get("title") or "").strip(),
                "href": str(entry.get("url") or "").strip(),
                "body": body_text,
                "published_date": str(entry.get("datePublished") or entry.get("dateLastCrawled") or "").strip(),
                "source": "LangSearch",
            }
            if (candidate["title"] or candidate["body"]) and _filter_irrelevant([candidate], query):
                items.append(candidate)
            if len(items) >= max_results:
                break
        return items
    except Exception:
        return []


def _google_news_rss(
    query: str,
    max_results: int = 4,
    time_range: str | None = None,
) -> list[dict[str, Any]]:
    try:
        q = query
        if time_range and "when:" not in q.lower():
            when_map = {"day": "1d", "week": "7d", "month": "30d", "year": "1y"}
            when = when_map.get(time_range)
            if when:
                q = f"{q} when:{when}"
        encoded = urllib.parse.quote(q)
        is_vn = is_vietnamese_query(query)
        lang_params = "hl=vi&gl=VN&ceid=VN:vi" if is_vn else "hl=en-US&gl=US&ceid=US:en"
        url = f"https://news.google.com/rss/search?q={encoded}&{lang_params}"
        resp = requests.get(url, headers=HEADERS, timeout=6)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        items: list[dict[str, Any]] = []
        for elem in root.findall(".//item"):
            title = (elem.findtext("title") or "").strip()
            link = (elem.findtext("link") or "").strip()
            pub_date = (elem.findtext("pubDate") or "").strip()
            desc = BeautifulSoup(
                elem.findtext("description") or "", "html.parser"
            ).get_text(" ", strip=True)
            body = desc or title
            candidate = {
                "title": title,
                "href": link,
                "body": body,
                "published_date": pub_date,
                "source": "Google News",
            }
            if _filter_irrelevant([candidate], query):
                items.append(candidate)
            if len(items) >= max_results:
                break
        return items
    except Exception:
        return []


def _wikipedia_search(query: str, max_results: int = 3, lang: str = "vi") -> list[dict[str, Any]]:
    try:
        resp = requests.get(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "utf8": 1,
                "format": "json",
                "srlimit": max_results + 2,
            },
            headers=HEADERS,
            timeout=6,
        )
        resp.raise_for_status()
        data = resp.json() or {}
        raw_items = ((data.get("query") or {}).get("search")) or []
        out: list[dict[str, Any]] = []
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            snippet = BeautifulSoup(str(item.get("snippet") or ""), "html.parser").get_text(" ", strip=True)
            href = (
                f"https://{lang}.wikipedia.org/wiki/"
                f"{urllib.parse.quote(title.replace(' ', '_'))}"
                if title else ""
            )
            candidate = {
                "title": title,
                "href": href,
                "body": snippet,
                "published_date": "",
                "source": f"Wikipedia ({lang})",
            }
            if (title or snippet) and _filter_irrelevant([candidate], query):
                out.append(candidate)
            if len(out) >= max_results:
                break
        return out
    except Exception:
        return []


def _ddgs_search(
    query: str,
    max_results: int = 4,
    time_range: str | None = None,
) -> list[dict[str, Any]]:
    regions = ("vn-vi", "wt-wt") if is_vietnamese_query(query) else ("wt-wt", "vn-vi")
    tl = None
    if time_range:
        tl = {"day": "d", "week": "w", "month": "m", "year": "y"}.get(time_range)

    is_news_intent = bool(time_range) or bool(_NEWS_VOLATILITY_RE.search(query)) or bool(_SPORTS_QUERY_RE.search(query)) or any(
        k in query.lower()
        for k in ("tin tức", "news", "trận đấu", "kết quả", "lịch thi đấu", "thời sự")
    )

    for attempt, region in enumerate(regions, start=1):
        try:
            with DDGS(timeout=6) as ddgs:
                items: list[dict[str, Any]] = []
                if is_news_intent and tl and hasattr(ddgs, "news"):
                    try:
                        items = list(ddgs.news(
                            query, region=region, timelimit=tl, max_results=max_results + 2,
                        ))
                    except Exception:
                        items = []
                if not items:
                    try:
                        items = list(ddgs.text(
                            query, region=region, timelimit=tl, max_results=max_results + 2,
                        ))
                    except TypeError:
                        items = list(ddgs.text(query, region=region, max_results=max_results + 2))
                clean_items = _filter_irrelevant(items, query)
                if clean_items:
                    for it in clean_items:
                        it.setdefault("source", "DuckDuckGo")
                    return clean_items[:max_results]
        except Exception:
            if attempt == 1:
                time.sleep(0.25)
    return []


# ======================================================================
# XẾP HẠNG & ĐIỀU PHỐI
# ======================================================================


def _score_result(
    item: dict[str, Any], query: str, time_range: str | None = None
) -> float:
    title = (item.get("title") or "").lower()
    body = (item.get("body") or item.get("snippet") or "").lower()
    url = (item.get("href") or item.get("url") or "").lower()
    tokens = [t for t in re.findall(r"[\wà-ỹ]+", query.lower()) if len(t) >= 2]
    score = 0.0

    for tok in tokens:
        if tok in title:
            score += 2.2
        if tok in body:
            score += 1.0
    if any(hint in url for hint in _CREDIBLE_DOMAIN_HINTS):
        score += 2.0

    pub_dt = _parse_published_date(str(item.get("published_date") or ""))
    if pub_dt is not None:
        try:
            age = datetime.now(timezone.utc) - pub_dt
        except Exception:
            age = None
        if age is not None:
            if age <= timedelta(hours=6):
                score += 4.6
            elif age <= timedelta(days=1):
                score += 3.5
            elif age <= timedelta(days=7):
                score += 2.5
            elif age <= timedelta(days=30):
                score += 1.2
            elif age <= timedelta(days=365):
                score += 0.3
            else:
                score -= 1.5
    elif time_range:
        score -= 1.2

    cur_year = datetime.now(timezone.utc).year
    cur_y_str = str(cur_year)
    prev_y_str = str(cur_year - 1)
    combined_txt = f"{title} {body[:600]}"
    if time_range or _TIME_INTENT_STRONG.search(query):
        if cur_y_str in combined_txt:
            score += 2.4
        elif prev_y_str in combined_txt:
            score += 0.6
        # Phạt mạnh kết quả nhắc năm cũ (2021-2024) khi đang hỏi "hiện nay" / "mới nhất"
        stale_years = [str(y) for y in range(2020, cur_year - 1) if str(y) in combined_txt]
        if stale_years and cur_y_str not in combined_txt:
            score -= 2.5 * len(stale_years)

    if len(body) > 150:
        score += 0.5
    if item.get("source") == "Tavily":
        score += 1.2
    elif item.get("source") == "LangSearch":
        score += 1.1
    return score


def _search_single_query(
    query: str,
    max_results: int = 4,
    deep_mode: bool = False,
    time_range: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    refined = _refine_query(query)
    if not refined:
        return [], ""

    search_depth = "advanced" if deep_mode else "basic"
    collected: list[dict[str, Any]] = []
    tavily_answer = ""

    # 1) Ưu tiên Tavily; ở chế độ deep_mode (báo cáo/nghiên cứu sâu) kết hợp song song cả 2 key Tavily + LangSearch
    if deep_mode:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_tav = pool.submit(
                _tavily_search,
                refined,
                max_results=max_results,
                search_depth=search_depth,
                time_range=time_range,
            )
            f_ls = pool.submit(
                _langsearch_search,
                refined,
                max_results=max_results,
                deep_mode=True,
                time_range=time_range,
            )
            try:
                tavily_items, tavily_answer = f_tav.result()
                collected.extend(tavily_items)
            except Exception:
                pass
            try:
                collected.extend(f_ls.result() or [])
            except Exception:
                pass
    else:
        tavily_items, tavily_answer = _tavily_search(
            refined, max_results=max_results, search_depth=search_depth, time_range=time_range,
        )
        collected.extend(tavily_items)

        if len(collected) < max_results:
            langsearch_items = _langsearch_search(
                refined, max_results=max_results, deep_mode=deep_mode, time_range=time_range,
            )
            collected.extend(langsearch_items)

    # 2) Nếu chưa đủ hoặc đang ở chế độ nghiên cứu sâu / có ý định thời gian / thời sự / bóng đá / biến động
    #    -> gọi song song Google News RSS + DDGS news để không bỏ lỡ tỷ số, tin nóng hay biến động mới nhất.
    is_live_topic = bool(time_range) or bool(_SPORTS_QUERY_RE.search(refined)) or bool(_NEWS_VOLATILITY_RE.search(refined))
    if deep_mode or len(collected) < 3 or is_live_topic:
        wiki_lang = "vi" if is_vietnamese_query(refined) else "en"
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(_ddgs_search, refined, max_results, time_range),
                pool.submit(_google_news_rss, refined, min(max_results + 1, 5), time_range),
            ]
            if not _SPORTS_QUERY_RE.search(refined) and not is_live_topic:
                futs.append(pool.submit(_wikipedia_search, refined, 2, wiki_lang))
            for fut in as_completed(futs):
                try:
                    collected.extend(fut.result() or [])
                except Exception:
                    continue

    return collected, tavily_answer


def search_web(
    query: str,
    max_results: int = 5,
    deep_read: bool = False,
    queries: list[str] | None = None,
    recency: str | None = None,
) -> dict[str, Any]:
    """Tìm kiếm thông tin đa nguồn trên Internet và trả về cấu trúc dữ liệu sạch."""
    raw_queries = [q.strip() for q in (queries or [query]) if q and q.strip()]
    if not raw_queries:
        return {
            "ok": False, "results": [], "context_text": "",
            "queries_used": [], "sources_count": 0,
            "error": "Từ khóa tìm kiếm trống.",
        }

    time_range = recency or detect_time_range(" ".join(raw_queries))
    cache_key = f"{'|'.join(q.lower() for q in raw_queries)}|{max_results}|{int(deep_read)}|{time_range or 'evergreen'}"
    ttl_s = _CACHE_TTL_NEWS_S if time_range in ("day", "week", "month") else _CACHE_TTL_EVERGREEN_S
    now_mono = time.monotonic()
    cached_entry = _SEARCH_CACHE.get(cache_key)
    if cached_entry and (now_mono - cached_entry[0]) <= ttl_s:
        hit = dict(cached_entry[1])
        hit["cache_hit"] = True
        return hit

    direct_urls = extract_urls(" ".join(raw_queries), limit=3)
    direct_results: list[dict[str, Any]] = []
    if direct_urls:
        with ThreadPoolExecutor(max_workers=min(3, len(direct_urls))) as pool:
            for page in pool.map(lambda u: fetch_url_content(u, timeout=6, max_chars=2600), direct_urls):
                if page.get("content"):
                    direct_results.append({
                        "title": page.get("title") or page["url"],
                        "href": page["url"],
                        "body": page["content"],
                        "published_date": page.get("published_at") or "",
                        "updated_at": page.get("updated_at") or "",
                        "source": "Đọc trực tiếp URL",
                    })

    all_raw: list[dict[str, Any]] = list(direct_results)
    tavily_answers: list[str] = []

    search_queries: list[str] = []
    for q in raw_queries[:3]:
        stripped = _URL_RE.sub("", q).strip()
        if stripped:
            search_queries.append(stripped)
    if not search_queries and not direct_results:
        search_queries = raw_queries[:1]

    if search_queries:
        if len(search_queries) == 1:
            items, ans = _search_single_query(
                search_queries[0], max_results=max_results,
                deep_mode=deep_read, time_range=time_range,
            )
            all_raw.extend(items)
            if ans:
                tavily_answers.append(ans)
        else:
            with ThreadPoolExecutor(max_workers=min(3, len(search_queries))) as pool:
                futs = [
                    pool.submit(_search_single_query, sq, max_results, deep_read, time_range)
                    for sq in search_queries
                ]
                for fut in as_completed(futs):
                    try:
                        items, ans = fut.result()
                        all_raw.extend(items)
                        if ans:
                            tavily_answers.append(ans)
                    except Exception:
                        continue

    if not all_raw:
        return {
            "ok": False,
            "status": "no_results",
            "results": [],
            "context_text": "",
            "queries_used": search_queries or raw_queries,
            "sources_count": 0,
            "retrieved_at": system_clock.get_system_time_snapshot().get("iso"),
            "error": "Không tìm thấy kết quả phù hợp trên Internet.",
        }

    # Hậu lọc theo độ mới (không áp dụng cho direct URLs)
    if time_range and direct_results:
        search_only = [it for it in all_raw if it.get("source") != "Đọc trực tiếp URL"]
        filtered = _filter_by_recency(search_only, time_range)
        all_raw = direct_results + filtered
    elif time_range:
        all_raw = _filter_by_recency(all_raw, time_range)

    combined_q = " ".join(search_queries or raw_queries)
    deduped: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    for item in all_raw:
        url = str(item.get("href") or item.get("url") or "").strip()
        norm_url = _normalize_url(url)
        norm_title = clean_text(str(item.get("title") or ""), 120).lower()
        if norm_url and norm_url in seen_urls:
            continue
        if not norm_url and norm_title and norm_title in seen_titles:
            continue
        if norm_url:
            seen_urls.add(norm_url)
        if norm_title:
            seen_titles.add(norm_title)
        deduped.append(item)

    ranked = sorted(
        deduped,
        key=lambda it: (
            100.0 if it.get("source") == "Đọc trực tiếp URL"
            else _score_result(it, combined_q, time_range)
        ),
        reverse=True,
    )[:max_results]

    if deep_read:
        to_fetch = [
            (idx, it) for idx, it in enumerate(ranked[:3])
            if it.get("source") != "Đọc trực tiếp URL"
            and (it.get("href") or it.get("url"))
            and len(str(it.get("body") or it.get("snippet") or "")) < 900
        ]
        if to_fetch:
            with ThreadPoolExecutor(max_workers=len(to_fetch)) as pool:
                future_map = {
                    pool.submit(
                        fetch_page_snippet,
                        str(it.get("href") or it.get("url") or ""),
                        5, 1400,
                    ): idx for idx, it in to_fetch
                }
                for fut in as_completed(future_map):
                    idx = future_map[fut]
                    try:
                        extra = fut.result()
                        if len(extra) > len(str(ranked[idx].get("body") or "")):
                            ranked[idx]["body"] = extra
                    except Exception:
                        pass

    cleaned_results: list[dict[str, Any]] = []
    context_blocks: list[str] = []

    clk = system_clock.get_system_time_snapshot()
    retrieved_at = clk.get("iso")
    now_str = clk.get("display_full") or datetime.now().strftime("%d/%m/%Y %H:%M")
    header_lines = [
        f"[THỜI ĐIỂM HỆ THỐNG / THU THẬP (retrieved_at)]: {now_str}",
        "[QUY TẮC NGÀY THÁNG BẮT BUỘC]: Không suy đoán ngày xuất bản. "
        f"Nguồn không có ngày xác thực phải ghi chính xác: '{source_verifier.UNKNOWN_DATE_LABEL}'.",
    ]
    if time_range:
        range_desc = {
            "day": "24 giờ qua (hôm nay)",
            "week": "7 ngày qua (tuần này)",
            "month": "30 ngày qua (tháng này)",
            "year": "365 ngày qua (năm nay)",
        }.get(time_range, time_range)
        header_lines.append(
            f"[Ý ĐỊNH THỜI GIAN]: người dùng hỏi về '{range_desc}' — "
            f"ưu tiên tuyệt đối nguồn mới có ngày xác thực, KHÔNG trộn dữ liệu năm cũ với năm hiện tại"
        )
    header_lines.append(
        "[XẾP HẠNG ĐỘ TIN CẬY]: Bậc 1 (Nguồn chính thức) > Bậc 2 (Tài liệu kỹ thuật/leaderboard) "
        "> Bậc 3 (Báo chí uy tín) > Bậc 4 (Học thuật) > Bậc 5 (Cộng đồng) > Bậc 6 (Blog phụ)."
    )
    context_blocks.append("\n".join(header_lines))

    snippet_limit = 1350 if deep_read else 550
    for idx, item in enumerate(ranked, start=1):
        title = clean_text(item.get("title") or "Nguồn tham khảo", max_chars=150)
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = clean_text(item.get("body") or item.get("snippet") or "", max_chars=snippet_limit)
        pub_raw = str(item.get("published_date") or "").strip()
        source_name = str(item.get("source") or "").strip()
        c_type = "news" if time_range in ("day", "week") else "web"
        verified_rec = source_verifier.build_verified_source_record(
            title=title,
            source=source_name,
            url=url,
            published_at=pub_raw or None,
            updated_at=item.get("updated_at"),
            event_at=item.get("event_at"),
            retrieved_at=retrieved_at,
            content_type=c_type,
            platform="web",
            snippet=snippet,
            query=combined_q,
            verified_content=bool(deep_read and len(snippet) >= 350),
        )
        # Giữ tương thích trường published_date cũ
        verified_rec["published_date"] = verified_rec["published_at"] or ""
        cleaned_results.append(verified_rec)

        pub_display = verified_rec["display_published_at"]
        badge = _recency_badge(verified_rec["published_at"] or "")
        meta_parts = [
            badge,
            f"Tin cậy bậc {verified_rec['reliability']['tier']} ({verified_rec['reliability']['label']})",
            f"Ngày phát hành: {pub_display}",
        ]
        if verified_rec.get("updated_at"):
            meta_parts.append(f"Cập nhật: {verified_rec['updated_at']}")
        if source_name:
            meta_parts.append(f"Kênh: {source_name}")
        meta_parts.append(f"Xác minh: {verified_rec['verification_status']}")

        context_blocks.append(
            f"[Nguồn {idx}] {title}\n"
            + " | ".join(meta_parts) + "\n"
            + (f"URL: {url}\n" if url else "")
            + f"Nội dung: {snippet}"
        )

    conflicts = source_verifier.detect_source_contradictions(cleaned_results)
    if conflicts:
        c_lines = ["[CẢNH BÁO MÂU THUẪN / CHÊNH LỆCH THỜI GIAN GIỮA CÁC NGUỒN]:"]
        for c in conflicts[:4]:
            c_lines.append(
                f"- '{c['source_a']}' ({c['date_a']}) vs '{c['source_b']}' ({c['date_b']}): {c['reason']}"
            )
        context_blocks.append("\n".join(c_lines))

    if tavily_answers:
        context_blocks.append(
            "[CẢNH BÁO QUAN TRỌNG] Đoạn dưới đây là tóm tắt sơ bộ của công cụ tìm kiếm, "
            "CÓ THỂ SAI hoặc lỗi thời. TUYỆT ĐỐI KHÔNG dùng làm nguồn chính. "
            "Luôn đối chiếu với nội dung [Nguồn 1..N] ở trên.\n"
            f"{tavily_answers[0]}"
        )

    has_any_date = any(r.get("published_at") for r in cleaned_results)
    result_payload = {
        "ok": True,
        "status": "ok" if (has_any_date or not time_range) else "unverified",
        "results": cleaned_results,
        "conflicts": conflicts,
        "context_text": "\n\n---\n\n".join(context_blocks),
        "queries_used": search_queries or raw_queries,
        "sources_count": len(cleaned_results),
        "time_range": time_range,
        "retrieved_at": retrieved_at,
        "cache_hit": False,
        "error": None,
    }
    if len(_SEARCH_CACHE) >= 64:
        oldest_k = min(_SEARCH_CACHE, key=lambda k: _SEARCH_CACHE[k][0])
        _SEARCH_CACHE.pop(oldest_k, None)
    _SEARCH_CACHE[cache_key] = (time.monotonic(), result_payload)
    return result_payload


search = search_web
