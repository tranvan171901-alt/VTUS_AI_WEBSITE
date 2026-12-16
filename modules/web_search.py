from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse
import warnings
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
import requests

warnings.filterwarnings("ignore", category=RuntimeWarning)

try:
    from dotenv import load_dotenv

    _ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
    load_dotenv(dotenv_path=_ENV_PATH, override=False)
except ImportError:
    pass

CURRENT_YEAR = "2026"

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

_SOCIAL_INTENT_RE = re.compile(
    r"\b(mạng xã hội|facebook|fb|tiktok|tik tok|threads|reddit|cộng đồng|bàn luận|ý kiến dư luận|review thực tế)\b",
    re.IGNORECASE,
)

_FRESH_INTENT_RE = re.compile(
    r"\b(mới nhất|hôm nay|gần đây|hiện nay|hiện tại|thời sự|cập nhật|tuần này|tháng này|năm nay|latest|today|recent|current)\b",
    re.IGNORECASE,
)

_TODAY_INTENT_RE = re.compile(
    r"\b(hôm nay|trong ngày|24h|vừa qua|mới công bố|today|breaking)\b",
    re.IGNORECASE,
)

_WEEK_INTENT_RE = re.compile(
    r"\b(tuần này|7 ngày|mấy ngày qua|gần đây|this week)\b",
    re.IGNORECASE,
)

_BOILERPLATE_PREFIX_RE = re.compile(
    r"^(hãy\s+|giúp\s+(mình|tôi)\s+|cho\s+(mình|tôi)\s+biết\s+|tìm\s+(kiếm\s+)?(giúp\s+(mình|tôi)\s+)?|tra\s+cứu\s+|thông\s+tin\s+cập\s+nhật\s+mới\s+nhất\s+(trên\s+(internet|web|mạng)\s*)?(về\s+)?|cập\s+nhật\s+(mới\s+nhất\s+)?(về\s+)?)",
    re.IGNORECASE,
)

_STOP_TOKENS = {
    "và", "hay", "hoặc", "của", "cho", "với", "từ", "trong", "trên", "về",
    "là", "các", "những", "một", "này", "đó", "khi", "như", "để", "thì",
    "mới", "nhất", "hôm", "nay", "gần", "đây", "thông", "tin", "cập", "nhật",
    "the", "and", "for", "with", "from", "that", "this", "what", "when", "latest", "news",
}

_VI_TO_EN_TECH_HINTS: list[tuple[str, str]] = [
    ("công nghệ ai", "latest AI technology developments"),
    ("trí tuệ nhân tạo", "artificial intelligence news"),
    ("mô hình ngôn ngữ", "large language models"),
    ("học máy", "machine learning"),
    ("bảo mật", "cybersecurity"),
    ("chứng khoán", "stock market"),
    ("kinh tế", "economy"),
]

_VN_TRUSTED_DOMAINS: list[str] = [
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

_EXCLUDED_SOCIAL_DOMAINS: list[str] = [
    "instagram.com",
    "facebook.com",
    "tiktok.com",
    "threads.net",
    "x.com",
    "twitter.com",
]

_CREDIBLE_DOMAIN_HINTS = (
    ".gov.vn",
    ".edu.vn",
    "baochinhphu.vn",
    "thuvienphapluat.vn",
    "vnexpress.net",
    "tuoitre.vn",
    "thanhnien.vn",
    "vietnamnet.vn",
    "cafef.vn",
    "vneconomy.vn",
    "wikipedia.org",
    "github.com",
    "docs.python.org",
    "docs.streamlit.io",
    "arxiv.org",
    "reuters.com",
    "bbc.com",
)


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


def _get_langsearch_key() -> str:
    return _get_secret("LANGSEARCH_API_KEY")


def _get_tavily_key() -> str:
    return _get_secret("TAVILY_API_KEY")


def _get_serpapi_key() -> str:
    return _get_secret("SERPAPI_KEY")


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
            (k, v)
            for k, v in query_pairs
            if not k.lower().startswith("utm_") and k.lower() not in ("fbclid", "gclid", "ref")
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
        w in lower for w in ("viet nam", "vietnam", "gia xang", "gia vang", "ty gia", "hom nay")
    )


def _wants_social_search(query: str) -> bool:
    return bool(_SOCIAL_INTENT_RE.search(query or ""))


def _infer_langsearch_freshness(query: str) -> str:
    q = query or ""
    if _TODAY_INTENT_RE.search(q):
        return "oneDay"
    if _WEEK_INTENT_RE.search(q):
        return "oneWeek"
    if _FRESH_INTENT_RE.search(q) or CURRENT_YEAR in q:
        return "oneMonth"
    return "noLimit"


def _extract_readable_html(html_text: str, max_chars: int = 2400) -> tuple[str, str]:
    """Trích xuất tiêu đề + nội dung chính (headings, paragraphs, lists, tables) từ HTML."""
    soup = BeautifulSoup(html_text, "html.parser")
    page_title = clean_text(soup.title.get_text(" ", strip=True), max_chars=160) if soup.title else ""

    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "svg", "form", "iframe"]):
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


def fetch_url_content(url: str, timeout: int = 6, max_chars: int = 2400) -> dict[str, str]:
    """Đọc nội dung sạch từ một URL cụ thể."""
    if not url or not url.startswith(("http://", "https://")):
        return {"url": url, "title": "", "content": ""}
    if "news.google.com/rss/articles/" in url:
        return {"url": url, "title": "", "content": ""}
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True)
        resp.raise_for_status()
        ctype = resp.headers.get("Content-Type", "").lower()
        if "text/html" not in ctype and "application/xhtml" not in ctype:
            if "text/plain" in ctype or "application/json" in ctype:
                return {
                    "url": resp.url or url,
                    "title": url,
                    "content": clean_text(resp.text, max_chars=max_chars),
                }
            return {"url": url, "title": "", "content": ""}
        resp.encoding = resp.encoding or resp.apparent_encoding or "utf-8"
        title, content = _extract_readable_html(resp.text, max_chars=max_chars)
        return {"url": resp.url or url, "title": title, "content": content}
    except Exception:
        return {"url": url, "title": "", "content": ""}


def fetch_page_snippet(url: str, timeout: int = 4, max_chars: int = 1000) -> str:
    """Đọc nội dung chính của một trang web khi cần."""
    res = fetch_url_content(url, timeout=timeout, max_chars=max_chars)
    return res.get("content", "")


def _refine_query(query: str) -> str:
    q = re.sub(r"\s+", " ", (query or "")).strip(" \t\r\n?!.")
    if not q:
        return ""

    q = _BOILERPLATE_PREFIX_RE.sub("", q).strip(" \t\r\n?!.:-") or q

    lower = q.lower()
    if ("tỷ lệ sinh" in lower or "ti le sinh" in lower or "mức sinh" in lower) and "dân số" not in lower:
        q = f"{q} dân số Việt Nam"

    has_vn_hint = any(
        k in lower for k in ("việt nam", "viet nam", "vietnam", "tp.hcm", "hà nội", "sjc", "pvoil", "petrolimex")
    )
    if is_vietnamese_query(q) and not has_vn_hint and len(q) <= 100:
        if any(k in lower for k in ("giá ", "tỷ giá", "thông tư", "nghị định", "luật", "thời tiết", "tin tức")):
            q = f"{q} Việt Nam"

    has_year = bool(re.search(r"\b20\d{2}\b", q))
    if _FRESH_INTENT_RE.search(q) and not has_year and len(q) <= 90:
        q = f"{q} {CURRENT_YEAR}"

    return re.sub(r"\s+", " ", q).strip()


def _expand_search_queries(base_queries: list[str]) -> list[str]:
    """Tạo tối đa 3 truy vấn thông minh (tiếng Việt/gốc + biến thể ngắn hoặc tiếng Anh khi cần)."""
    expanded: list[str] = []
    seen: set[str] = set()

    def _add(cand: str) -> None:
        cleaned = re.sub(r"\s+", " ", (cand or "")).strip()
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            expanded.append(cleaned)

    for q in base_queries[:2]:
        refined = _refine_query(q)
        _add(refined)

        lower = refined.lower()
        if is_vietnamese_query(refined) and not _wants_social_search(refined):
            for vi_term, en_term in _VI_TO_EN_TECH_HINTS:
                if vi_term in lower:
                    en_q = f"{en_term} {CURRENT_YEAR}" if _FRESH_INTENT_RE.search(refined) else en_term
                    _add(en_q)
                    break

        if len(expanded) >= 3:
            break

    return expanded[:3]


def _filter_irrelevant(items: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    if _CURRENCY_NOISE_RE.search(query):
        return items
    out: list[dict[str, Any]] = []
    for item in items:
        combined = f"{item.get('title', '')} {item.get('href', '')} {item.get('body', '')}"
        if not _CURRENCY_NOISE_RE.search(combined):
            out.append(item)
    return out


def _langsearch_search(
    query: str,
    max_results: int = 4,
    deep_mode: bool = False,
) -> list[dict[str, Any]]:
    """Tìm kiếm qua LangSearch Web Search API nếu có LANGSEARCH_API_KEY."""
    api_key = _get_langsearch_key()
    if not api_key:
        return []

    freshness = _infer_langsearch_freshness(query)
    payload: dict[str, Any] = {
        "query": query,
        "count": max(1, min(max_results + 2, 12)),
        "freshness": freshness,
    }
    if deep_mode:
        payload["contents"] = {
            "text": {"max_characters": 1500},
            "highlights": True,
        }
    else:
        payload["contents"] = {
            "text": False,
            "highlights": True,
        }

    try:
        resp = requests.post(
            "https://api.langsearch.com/v1/web-search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=12,
        )
        resp.raise_for_status()
        data = resp.json() or {}
        web_pages = ((data.get("data") or {}).get("webPages") or {}).get("value") or []
        items: list[dict[str, Any]] = []
        for entry in web_pages:
            if not isinstance(entry, dict):
                continue
            highlights = entry.get("highlights") or []
            hl_text = " ... ".join(str(h).strip() for h in highlights if isinstance(h, str) and h.strip())
            full_text = str(entry.get("text") or "").strip()
            snippet = str(entry.get("snippet") or "").strip()
            body = full_text or hl_text or snippet
            candidate = {
                "title": str(entry.get("name") or "").strip(),
                "href": str(entry.get("url") or "").strip(),
                "body": body,
                "published_date": str(entry.get("datePublished") or "").strip(),
                "source": "LangSearch",
            }
            if (candidate["title"] or candidate["body"]) and _filter_irrelevant([candidate], query):
                items.append(candidate)
            if len(items) >= max_results:
                break
        return items
    except Exception:
        return []


def _tavily_search(
    query: str,
    max_results: int = 4,
    search_depth: str = "basic",
    prefer_vn_domains: bool = True,
) -> tuple[list[dict[str, Any]], str]:
    """Tìm kiếm qua Tavily API nếu có cấu hình TAVILY_API_KEY."""
    api_key = _get_tavily_key()
    if not api_key:
        return [], ""

    allow_social = _wants_social_search(query)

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

    try:
        data: dict[str, Any] = {}
        if prefer_vn_domains and is_vietnamese_query(query) and not allow_social:
            data = _call({
                "query": query,
                "topic": "general",
                "max_results": max_results + 2,
                "search_depth": search_depth,
                "include_answer": True,
                "include_domains": _VN_TRUSTED_DOMAINS,
            })

        if not (data.get("results") or data.get("answer")):
            payload: dict[str, Any] = {
                "query": query,
                "topic": "general",
                "max_results": max_results + 2,
                "search_depth": search_depth,
                "include_answer": True,
            }
            if not allow_social:
                payload["exclude_domains"] = _EXCLUDED_SOCIAL_DOMAINS
            data = _call(payload)

        answer = str(data.get("answer") or "").strip()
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
        return items, answer
    except Exception:
        return [], ""


def _serpapi_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Tìm kiếm qua SerpAPI nếu có cấu hình SERPAPI_KEY."""
    api_key = _get_serpapi_key()
    if not api_key:
        return []
    try:
        is_vn = is_vietnamese_query(query)
        resp = requests.get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google",
                "q": query,
                "hl": "vi" if is_vn else "en",
                "gl": "vn" if is_vn else "us",
                "num": max_results + 2,
                "api_key": api_key,
            },
            headers=HEADERS,
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json() or {}
        organic = data.get("organic_results") or []
        items: list[dict[str, Any]] = []
        for entry in organic:
            if not isinstance(entry, dict):
                continue
            item = {
                "title": str(entry.get("title") or "").strip(),
                "href": str(entry.get("link") or "").strip(),
                "body": str(entry.get("snippet") or "").strip(),
                "published_date": str(entry.get("date") or "").strip(),
                "source": "Google/SerpAPI",
            }
            if (item["title"] or item["body"]) and _filter_irrelevant([item], query):
                items.append(item)
            if len(items) >= max_results:
                break
        return items
    except Exception:
        return []


def _google_news_rss(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Lấy tin tức & bài viết qua Google News RSS."""
    try:
        encoded = urllib.parse.quote(query)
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
            desc = BeautifulSoup(elem.findtext("description") or "", "html.parser").get_text(" ", strip=True)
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
    """Tìm kiếm qua Wikipedia (vi hoặc en)."""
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
            href = f"https://{lang}.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}" if title else ""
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


def _ddgs_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Tìm kiếm qua DuckDuckGo."""
    regions = ("vn-vi", "wt-wt") if is_vietnamese_query(query) else ("wt-wt", "vn-vi")
    for attempt, region in enumerate(regions, start=1):
        try:
            with DDGS(timeout=6) as ddgs:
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


def _score_result(item: dict[str, Any], query: str) -> float:
    title = (item.get("title") or "").lower()
    body = (item.get("body") or item.get("snippet") or "").lower()
    url = (item.get("href") or item.get("url") or "").lower()
    pub_date = str(item.get("published_date") or "").lower()
    combined_text = f"{title} {body}"

    raw_tokens = [t for t in re.findall(r"[\wà-ỹ]+", (query or "").lower()) if len(t) >= 2]
    key_tokens = [t for t in raw_tokens if t not in _STOP_TOKENS] or raw_tokens

    score = 0.0
    matched_keys = 0
    for tok in key_tokens:
        in_title = tok in title
        in_body = tok in body
        if in_title:
            score += 2.6
        if in_body:
            score += 1.2
        if in_title or in_body:
            matched_keys += 1

    if key_tokens:
        coverage = matched_keys / len(key_tokens)
        score += coverage * 2.5
        if coverage < 0.4:
            score -= 2.5

    if any(hint in url for hint in _CREDIBLE_DOMAIN_HINTS):
        score += 2.2

    if _wants_social_search(query) and any(
        dom in url for dom in ("facebook.com", "tiktok.com", "threads.net", "reddit.com")
    ):
        score += 2.4

    is_fresh_query = bool(_FRESH_INTENT_RE.search(query or "") or CURRENT_YEAR in (query or ""))
    if CURRENT_YEAR in pub_date or f"/{CURRENT_YEAR}/" in url or f"-{CURRENT_YEAR}-" in url or CURRENT_YEAR in combined_text:
        score += 1.8 if is_fresh_query else 0.7
    elif is_fresh_query:
        old_years = [y for y in re.findall(r"\b(202[0-5])\b", f"{pub_date} {url} {title}")]
        if old_years:
            score -= 2.0

    if pub_date:
        score += 0.6
    if len(body) > 150:
        score += 0.5
    if item.get("source") == "LangSearch":
        score += 1.4
    elif item.get("source") == "Tavily":
        score += 1.2
    elif item.get("source") == "Google/SerpAPI":
        score += 1.0
    return score


def _search_single_query(
    query: str,
    max_results: int = 4,
    deep_mode: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    refined = _refine_query(query)
    if not refined:
        return [], ""

    search_depth = "advanced" if deep_mode else "basic"
    collected: list[dict[str, Any]] = []
    tavily_answer = ""

    # 1) Ưu tiên LangSearch trước, sau đó tới Tavily & SerpAPI
    lang_items = _langsearch_search(refined, max_results=max_results, deep_mode=deep_mode)
    collected.extend(lang_items)

    if len(collected) < max_results:
        tavily_items, tavily_answer = _tavily_search(refined, max_results=max_results, search_depth=search_depth)
        collected.extend(tavily_items)

    if len(collected) < max_results:
        serp_items = _serpapi_search(refined, max_results=max_results)
        collected.extend(serp_items)

    # 2) Nếu chưa đủ hoặc đang ở chế độ nghiên cứu sâu -> gọi song song nguồn miễn phí bổ sung
    if deep_mode or len(collected) < 2:
        wiki_lang = "vi" if is_vietnamese_query(refined) else "en"
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [
                pool.submit(_ddgs_search, refined, max_results),
                pool.submit(_google_news_rss, refined, min(max_results, 3)),
                pool.submit(_wikipedia_search, refined, 2, wiki_lang),
            ]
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
) -> dict[str, Any]:
    """Tìm kiếm thông tin đa nguồn trên Internet và trả về cấu trúc dữ liệu sạch."""
    raw_queries = [q.strip() for q in (queries or [query]) if q and q.strip()]
    if not raw_queries:
        return {
            "ok": False,
            "results": [],
            "context_text": "",
            "queries_used": [],
            "sources_count": 0,
            "error": "Từ khóa tìm kiếm trống.",
        }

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
                        "published_date": "",
                        "source": "Đọc trực tiếp URL",
                    })

    all_raw: list[dict[str, Any]] = list(direct_results)
    tavily_answers: list[str] = []

    stripped_queries = []
    for q in raw_queries[:3]:
        stripped = _URL_RE.sub("", q).strip()
        if stripped:
            stripped_queries.append(stripped)

    search_queries = _expand_search_queries(stripped_queries) if stripped_queries else []
    if not search_queries and not direct_results:
        search_queries = _expand_search_queries(raw_queries[:1]) or raw_queries[:1]

    if search_queries:
        if len(search_queries) == 1:
            items, ans = _search_single_query(search_queries[0], max_results=max_results, deep_mode=deep_read)
            all_raw.extend(items)
            if ans:
                tavily_answers.append(ans)
        else:
            with ThreadPoolExecutor(max_workers=min(3, len(search_queries))) as pool:
                futs = [
                    pool.submit(_search_single_query, sq, max_results, deep_read)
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
            "results": [],
            "context_text": "",
            "queries_used": search_queries or raw_queries,
            "sources_count": 0,
            "error": "Không tìm thấy kết quả phù hợp trên Internet.",
        }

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
        key=lambda it: (100.0 if it.get("source") == "Đọc trực tiếp URL" else _score_result(it, combined_q)),
        reverse=True,
    )[:max_results]

    if deep_read:
        to_fetch = [
            (idx, it)
            for idx, it in enumerate(ranked[:3])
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
                        5,
                        1400,
                    ): idx
                    for idx, it in to_fetch
                }
                for fut in as_completed(future_map):
                    idx = future_map[fut]
                    try:
                        extra = fut.result()
                        if len(extra) > len(str(ranked[idx].get("body") or "")):
                            ranked[idx]["body"] = extra
                    except Exception:
                        pass

    cleaned_results: list[dict[str, str]] = []
    context_blocks: list[str] = []

    if tavily_answers:
        context_blocks.append(f"[Tóm tắt nhanh từ công cụ tìm kiếm]\n{tavily_answers[0]}")

    snippet_limit = 1350 if deep_read else 550
    for idx, item in enumerate(ranked, start=1):
        title = clean_text(item.get("title") or "Nguồn tham khảo", max_chars=150)
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = clean_text(item.get("body") or item.get("snippet") or "", max_chars=snippet_limit)
        pub_date = str(item.get("published_date") or "").strip()
        source_name = str(item.get("source") or "").strip()

        cleaned_results.append({
            "title": title,
            "url": url,
            "snippet": snippet,
            "published_date": pub_date,
            "source": source_name,
        })
        meta_parts = []
        if source_name:
            meta_parts.append(f"Kênh: {source_name}")
        if pub_date:
            meta_parts.append(f"Ngày: {pub_date}")
        meta_line = (" | ".join(meta_parts) + "\n") if meta_parts else ""
        context_blocks.append(
            f"[Nguồn {idx}] {title}\n"
            + meta_line
            + (f"URL: {url}\n" if url else "")
            + f"Nội dung: {snippet}"
        )

    return {
        "ok": True,
        "results": cleaned_results,
        "context_text": "\n\n---\n\n".join(context_blocks),
        "queries_used": search_queries or raw_queries,
        "sources_count": len(cleaned_results),
        "error": None,
    }


search = search_web
