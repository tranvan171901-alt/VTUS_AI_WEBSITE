from __future__ import annotations

"""
modules/social_search.py
Social Search Engine hợp pháp cho VTUS AI:
- Tìm bài viết/thảo luận công khai từ Reddit (JSON công khai), Hacker News (Algolia API),
  và video/kênh YouTube (oEmbed + tìm kiếm công khai qua DuckDuckGo site:youtube.com/watch).
- Tuân thủ điều khoản nền tảng, kiểm tra SSRF qua modules.security.validate_outbound_url,
  không vượt cơ chế bảo mật hay thu thập dữ liệu riêng tư.
- Tổng hợp cấu trúc để Brain Engine phân biệt ý kiến cộng đồng với sự thật đã kiểm chứng.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Any, Dict, List
import urllib.parse

from duckduckgo_search import DDGS
import requests

from modules.security import validate_outbound_url

_HEADERS = {
    "User-Agent": "VTUS-AI-Research/1.0 (+https://github.com/tranvan171901-alt/VTUS_AI_WEBSITE)",
    "Accept": "application/json, text/plain, */*",
}


def _clean_snippet(text: str, max_chars: int = 360) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) > max_chars:
        return cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def search_reddit(query: str, max_results: int = 4, sort: str = "relevance") -> List[Dict[str, Any]]:
    """Tìm bài thảo luận công khai trên Reddit qua endpoint search.json chính thức."""
    q = (query or "").strip()
    if not q:
        return []
    url = "https://www.reddit.com/search.json"
    ok, _ = validate_outbound_url(url, resolve_dns=False)
    if not ok:
        return []

    results: List[Dict[str, Any]] = []
    try:
        resp = requests.get(
            url,
            params={"q": q, "sort": sort, "t": "year", "limit": max(1, min(max_results + 2, 10))},
            headers=_HEADERS,
            timeout=7,
        )
        if resp.status_code == 200:
            children = (((resp.json() or {}).get("data") or {}).get("children")) or []
            for ch in children:
                d = ch.get("data") if isinstance(ch, dict) else None
                if not isinstance(d, dict) or d.get("over_18"):
                    continue
                permalink = str(d.get("permalink") or "").strip()
                post_url = f"https://www.reddit.com{permalink}" if permalink else str(d.get("url") or "")
                title = _clean_snippet(str(d.get("title") or ""), 160)
                body = _clean_snippet(str(d.get("selftext") or ""), 340)
                sub = str(d.get("subreddit_name_prefixed") or "reddit")
                score = int(d.get("score") or 0)
                comments = int(d.get("num_comments") or 0)
                if title:
                    results.append(
                        {
                            "platform": "Reddit",
                            "title": title,
                            "url": post_url,
                            "author": str(d.get("author") or ""),
                            "community": sub,
                            "engagement": f"{score} upvotes · {comments} bình luận",
                            "snippet": body or f"Thảo luận tại {sub} ({score} upvotes, {comments} bình luận).",
                        }
                    )
                if len(results) >= max_results:
                    return results
    except Exception:
        pass

    # Fallback qua DuckDuckGo site:reddit.com nếu Reddit JSON rate-limit
    try:
        with DDGS(timeout=6) as ddgs:
            items = list(ddgs.text(f"site:reddit.com {q}", max_results=max_results))
        for it in items:
            if not isinstance(it, dict):
                continue
            results.append(
                {
                    "platform": "Reddit",
                    "title": _clean_snippet(str(it.get("title") or ""), 160),
                    "url": str(it.get("href") or ""),
                    "author": "",
                    "community": "reddit",
                    "engagement": "",
                    "snippet": _clean_snippet(str(it.get("body") or ""), 340),
                }
            )
            if len(results) >= max_results:
                break
    except Exception:
        pass
    return results


def search_hackernews(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """Tìm thảo luận kỹ thuật & công nghệ công khai trên Hacker News qua Algolia API miễn phí."""
    q = (query or "").strip()
    if not q:
        return []
    url = "https://hn.algolia.com/api/v1/search"
    ok, _ = validate_outbound_url(url, resolve_dns=False)
    if not ok:
        return []
    try:
        resp = requests.get(
            url,
            params={"query": q, "tags": "story", "hitsPerPage": max(1, min(max_results, 8))},
            headers=_HEADERS,
            timeout=6,
        )
        resp.raise_for_status()
        hits = (resp.json() or {}).get("hits") or []
        out: List[Dict[str, Any]] = []
        for h in hits:
            if not isinstance(h, dict):
                continue
            oid = str(h.get("objectID") or "").strip()
            hn_url = f"https://news.ycombinator.com/item?id={oid}" if oid else str(h.get("url") or "")
            title = _clean_snippet(str(h.get("title") or ""), 160)
            pts = int(h.get("points") or 0)
            cmts = int(h.get("num_comments") or 0)
            if title:
                out.append(
                    {
                        "platform": "Hacker News",
                        "title": title,
                        "url": hn_url,
                        "author": str(h.get("author") or ""),
                        "community": "news.ycombinator.com",
                        "engagement": f"{pts} điểm · {cmts} bình luận",
                        "snippet": _clean_snippet(str(h.get("story_text") or h.get("url") or title), 300),
                    }
                )
        return out[:max_results]
    except Exception:
        return []


def search_youtube(query: str, max_results: int = 3) -> List[Dict[str, Any]]:
    """Tìm video YouTube công khai và bổ sung thông tin kênh qua endpoint YouTube oEmbed chính thức."""
    q = (query or "").strip()
    if not q:
        return []
    candidates: List[Dict[str, Any]] = []
    try:
        with DDGS(timeout=6) as ddgs:
            items = list(ddgs.text(f"site:youtube.com/watch {q}", max_results=max_results + 2))
        for it in items:
            if not isinstance(it, dict):
                continue
            href = str(it.get("href") or "").strip()
            if "youtube.com/watch" not in href and "youtu.be/" not in href:
                continue
            title = _clean_snippet(str(it.get("title") or ""), 160)
            author = ""
            # Lấy tên tác giả/tiêu đề chuẩn qua oEmbed nếu hợp lệ
            oembed_url = f"https://www.youtube.com/oembed?url={urllib.parse.quote(href, safe='')}&format=json"
            ok, _ = validate_outbound_url(oembed_url, resolve_dns=False)
            if ok:
                try:
                    oe = requests.get(oembed_url, headers=_HEADERS, timeout=4)
                    if oe.status_code == 200:
                        data = oe.json() or {}
                        title = _clean_snippet(str(data.get("title") or title), 160)
                        author = str(data.get("author_name") or "")
                except Exception:
                    pass
            candidates.append(
                {
                    "platform": "YouTube",
                    "title": title,
                    "url": href,
                    "author": author,
                    "community": f"Kênh: {author}" if author else "YouTube",
                    "engagement": "",
                    "snippet": _clean_snippet(str(it.get("body") or title), 320),
                }
            )
            if len(candidates) >= max_results:
                break
    except Exception:
        pass
    return candidates


def search_social(
    query: str,
    *,
    platforms: tuple[str, ...] = ("reddit", "youtube", "hackernews"),
    max_per_platform: int = 3,
) -> Dict[str, Any]:
    """
    Tìm kiếm thảo luận & nội dung cộng đồng đa nền tảng (Reddit, YouTube, Hacker News).
    """
    q = (query or "").strip()
    if not q:
        return {"ok": False, "results": [], "context_text": "", "error": "Từ khóa trống."}

    tasks: Dict[str, Any] = {}
    all_items: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        if "reddit" in platforms:
            tasks[pool.submit(search_reddit, q, max_per_platform)] = "Reddit"
        if "youtube" in platforms:
            tasks[pool.submit(search_youtube, q, max_per_platform)] = "YouTube"
        if "hackernews" in platforms:
            tasks[pool.submit(search_hackernews, q, max_per_platform)] = "Hacker News"

        for fut in as_completed(tasks):
            try:
                all_items.extend(fut.result() or [])
            except Exception:
                continue

    if not all_items:
        return {
            "ok": False,
            "results": [],
            "context_text": "",
            "error": "Không tìm thấy thảo luận cộng đồng phù hợp.",
        }

    blocks: List[str] = []
    for idx, item in enumerate(all_items, start=1):
        meta = " | ".join(
            p for p in (item.get("platform"), item.get("community"), item.get("engagement")) if p
        )
        blocks.append(
            f"[Cộng đồng {idx}] {item['title']}\n"
            f"Nền tảng: {meta}\n"
            f"URL: {item['url']}\n"
            f"Tóm tắt: {item['snippet']}"
        )

    context_text = (
        "Dữ liệu thảo luận cộng đồng (Lưu ý: Đây là quan điểm/trải nghiệm người dùng trên mạng xã hội, "
        "cần phân biệt với thông tin kiểm chứng chính thức):\n\n"
        + "\n\n---\n\n".join(blocks)
    )
    return {
        "ok": True,
        "results": all_items,
        "context_text": context_text,
        "sources_count": len(all_items),
        "error": None,
    }
