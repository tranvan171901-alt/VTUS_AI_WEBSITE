from __future__ import annotations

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

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

_CURRENCY_NOISE_RE = re.compile(
    r"tỷ giá|tỉ giá|ngoại tệ|chuyển đổi tiền tệ|currency converter|vietcombank|bidv",
    re.IGNORECASE,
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
        return cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def fetch_page_snippet(url: str, timeout: int = 4, max_chars: int = 800) -> str:
    """Đọc nội dung chính của một trang web khi cần."""
    if not url or not url.startswith(("http://", "https://")):
        return ""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        if "text/html" not in resp.headers.get("Content-Type", "").lower():
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        joined = " ".join(p for p in paragraphs if len(p) > 40)
        return clean_text(joined, max_chars=max_chars)
    except Exception:
        return ""


def _refine_query(query: str) -> str:
    q = re.sub(r"\s+", " ", (query or "")).strip(" \t\r\n?!.")
    lower = q.lower()
    if ("tỷ lệ sinh" in lower or "ti le sinh" in lower or "mức sinh" in lower) and "dân số" not in lower:
        q = f"{q} dân số Việt Nam"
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


def _tavily_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Ưu tiên tìm kiếm qua Tavily API nếu có cấu hình TAVILY_API_KEY."""
    api_key = _get_tavily_key()
    if not api_key:
        return []
    try:
        resp = requests.post(
            "https://api.tavily.com/search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "max_results": max_results + 2,
                "search_depth": "basic",
                "include_answer": False,
            },
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json() or {}
        raw_items = data.get("results") or []
        items: list[dict[str, Any]] = []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            candidate = {
                "title": str(entry.get("title") or "").strip(),
                "href": str(entry.get("url") or "").strip(),
                "body": str(entry.get("content") or "").strip(),
            }
            if (candidate["title"] or candidate["body"]) and _filter_irrelevant([candidate], query):
                items.append(candidate)
            if len(items) >= max_results:
                break
        return items
    except Exception:
        return []


def _serpapi_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Tìm kiếm qua SerpAPI nếu có cấu hình SERPAPI_KEY."""
    api_key = _get_serpapi_key()
    if not api_key:
        return []
    try:
        resp = requests.get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google",
                "q": query,
                "hl": "vi",
                "gl": "vn",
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
        url = f"https://news.google.com/rss/search?q={encoded}&hl=vi&gl=VN&ceid=VN:vi"
        resp = requests.get(url, headers=HEADERS, timeout=6)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        items: list[dict[str, Any]] = []
        for elem in root.findall(".//item"):
            title = (elem.findtext("title") or "").strip()
            link = (elem.findtext("link") or "").strip()
            pub_date = (elem.findtext("pubDate") or "").strip()
            desc = BeautifulSoup(elem.findtext("description") or "", "html.parser").get_text(" ", strip=True)
            body = " | ".join(p for p in (desc, f"Ngày đăng: {pub_date}" if pub_date else "") if p) or title
            candidate = {"title": title, "href": link, "body": body}
            if _filter_irrelevant([candidate], query):
                items.append(candidate)
            if len(items) >= max_results:
                break
        return items
    except Exception:
        return []


def _wikipedia_search(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Nguồn dự phòng qua Wikipedia tiếng Việt."""
    try:
        resp = requests.get(
            "https://vi.wikipedia.org/w/api.php",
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
            href = f"https://vi.wikipedia.org/wiki/{urllib.parse.quote(title.replace(' ', '_'))}" if title else ""
            candidate = {"title": title, "href": href, "body": snippet}
            if (title or snippet) and _filter_irrelevant([candidate], query):
                out.append(candidate)
            if len(out) >= max_results:
                break
        return out
    except Exception:
        return []


def _ddgs_search(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    """Dự phòng qua DuckDuckGo khi các nguồn khác chưa đủ."""
    for attempt in (1, 2):
        try:
            with DDGS(timeout=6) as ddgs:
                region = "vn-vi" if attempt == 1 else "wt-wt"
                items = list(ddgs.text(query, region=region, max_results=max_results + 2))
                clean_items = _filter_irrelevant(items, query)
                if clean_items:
                    return clean_items[:max_results]
        except Exception:
            if attempt == 1:
                time.sleep(0.3)
    return []


def search_web(query: str, max_results: int = 4, deep_read: bool = False) -> dict:
    """Tìm kiếm thông tin trên Internet và trả về cấu trúc dữ liệu sạch."""
    refined = _refine_query(query)
    if not refined:
        return {
            "ok": False,
            "results": [],
            "context_text": "",
            "error": "Từ khóa tìm kiếm trống.",
        }

    results_raw = _tavily_search(refined, max_results=max_results)
    if not results_raw:
        results_raw = _serpapi_search(refined, max_results=max_results)
    if not results_raw:
        results_raw = _google_news_rss(refined, max_results=max_results)
    if not results_raw:
        results_raw = _wikipedia_search(refined, max_results=min(max_results, 3))
    if not results_raw:
        results_raw = _ddgs_search(refined, max_results=max_results)

    if not results_raw:
        return {
            "ok": False,
            "results": [],
            "context_text": "",
            "error": "Không tìm thấy kết quả phù hợp trên Internet.",
        }

    cleaned_results = []
    context_blocks = []

    for idx, item in enumerate(results_raw, start=1):
        title = clean_text(item.get("title", "Nguồn tham khảo"), max_chars=150)
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = clean_text(item.get("body") or item.get("snippet") or "", max_chars=450)

        if deep_read and idx <= 2 and url:
            extra = fetch_page_snippet(url, max_chars=700)
            if len(extra) > len(snippet):
                snippet = extra

        cleaned_results.append({"title": title, "url": url, "snippet": snippet})
        context_blocks.append(
            f"[Nguồn {idx}] {title}\n"
            + (f"URL: {url}\n" if url else "")
            + f"Nội dung: {snippet}"
        )

    return {
        "ok": True,
        "results": cleaned_results,
        "context_text": "\n\n---\n\n".join(context_blocks),
        "error": None,
    }


search = search_web
