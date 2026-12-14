from concurrent.futures import ThreadPoolExecutor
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

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

_CURRENCY_NOISE_RE = re.compile(
    r"tỷ giá|tỉ giá|ngoại tệ|chuyển đổi tiền tệ|currency converter|vietcombank|bidv",
    re.IGNORECASE,
)


def clean_text(text: str, max_chars: int = 1200) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) > max_chars:
        return cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def fetch_page_snippet(url: str, timeout: int = 4, max_chars: int = 900) -> str:
    if not url or not url.startswith(("http://", "https://")):
        return ""
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
        if "text/html" not in response.headers.get("Content-Type", "").lower():
            return ""
        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        joined_text = " ".join(p for p in paragraphs if len(p) > 40)
        return clean_text(joined_text, max_chars=max_chars)
    except Exception:
        return ""


def _refine_query(query: str) -> str:
    return re.sub(r"\s+", " ", (query or "")).strip(" \t\r\n?!.")


def _filter_irrelevant(items: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    if _CURRENCY_NOISE_RE.search(query):
        return items
    return [
        item for item in items
        if not _CURRENCY_NOISE_RE.search(
            f"{item.get('title', '')} {item.get('href', '')} {item.get('body', '')}"
        )
    ]


def _ddgs_query(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    for attempt in (1, 2):
        try:
            with DDGS(timeout=7) as ddgs:
                region = "vn-vi" if attempt == 1 else "wt-wt"
                items = list(ddgs.text(query, region=region, max_results=max_results + 2))
                clean_items = _filter_irrelevant(items, query)
                if clean_items:
                    return clean_items[:max_results]
        except Exception:
            if attempt == 1:
                time.sleep(0.3)
    return []


def _google_news_rss_fallback(query: str, max_results: int = 4) -> list[dict[str, Any]]:
    try:
        rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=vi&gl=VN&ceid=VN:vi"
        resp = requests.get(rss_url, headers=HEADERS, timeout=6)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        items: list[dict[str, Any]] = []
        for elem in root.findall(".//item"):
            title = (elem.findtext("title") or "").strip()
            link = (elem.findtext("link") or "").strip()
            desc_text = BeautifulSoup(elem.findtext("description") or "", "html.parser").get_text(" ", strip=True)
            candidate = {"title": title, "href": link, "body": desc_text or title}
            if _filter_irrelevant([candidate], query):
                items.append(candidate)
            if len(items) >= max_results:
                break
        return items
    except Exception:
        return []


def search_web(query: str, max_results: int = 4, deep_read: bool = True) -> dict:
    refined_query = _refine_query(query)
    if not refined_query:
        return {"ok": False, "results": [], "context_text": "", "error": "Từ khóa trống."}

    raw_results = _ddgs_query(refined_query, max_results=max_results)
    if not raw_results:
        raw_results = _google_news_rss_fallback(refined_query, max_results=max_results)
    if not raw_results:
        return {"ok": False, "results": [], "context_text": "", "error": "Không tìm thấy kết quả."}

    deep_texts: dict[int, str] = {}
    if deep_read:
        targets = [
            (i, str(it.get("href") or it.get("url") or "").strip())
            for i, it in enumerate(raw_results[:2])
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {i: pool.submit(fetch_page_snippet, u) for i, u in targets if u}
            for i, fut in futures.items():
                try:
                    deep_texts[i] = fut.result(timeout=4.5)
                except Exception:
                    pass

    cleaned_results = []
    context_blocks = []
    for idx, item in enumerate(raw_results):
        title = clean_text(item.get("title", "Nguồn tham khảo"), max_chars=150)
        url = str(item.get("href") or item.get("url") or "").strip()
        snippet = clean_text(item.get("body") or item.get("snippet") or "", max_chars=450)
        if len(deep_texts.get(idx, "")) > len(snippet):
            snippet = deep_texts[idx]

        cleaned_results.append({"title": title, "url": url, "snippet": snippet})
        context_blocks.append(f"[Nguồn {idx + 1}] {title}\nURL: {url}\nNội dung: {snippet}")

    return {
        "ok": True,
        "results": cleaned_results,
        "context_text": "\n\n---\n\n".join(context_blocks),
        "error": None,
    }


search = search_web
