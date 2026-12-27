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
from typing import Any, Dict, List, Optional
import urllib.parse

try:
    from ddgs import DDGS
except ImportError:
    import warnings as _warnings
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RuntimeWarning)
        from duckduckgo_search import DDGS
import requests

from modules import adaptive_engine, source_verifier, system_clock, video_search, web_search
from modules.security import validate_outbound_url

_HEADERS = {
    "User-Agent": "VTUS-AI-Research/1.0 (+https://github.com/tranvan171901-alt/VTUS_AI_WEBSITE)",
    "Accept": "application/json, text/plain, */*",
}

PLATFORM_SITE_MAP: Dict[str, str] = {
    "tiktok": "tiktok.com",
    "reddit": "reddit.com",
    "facebook": "facebook.com",
    "youtube": "youtube.com",
    "instagram": "instagram.com",
}

_PLATFORM_DISPLAY: Dict[str, str] = {
    "tiktok": "TikTok",
    "reddit": "Reddit",
    "facebook": "Facebook",
    "youtube": "YouTube",
    "instagram": "Instagram",
}

_EXPLICIT_SITE_RE = re.compile(r"\bsite\s*:\s*(?:www\.)?([a-z0-9.\-]+\.[a-z]{2,})", re.IGNORECASE)


def detect_requested_social_platforms(query: str) -> List[str]:
    """
    Nhận diện chính xác nền tảng mạng xã hội người dùng yêu cầu (hỗ trợ cả `site:domain`).
    Không tự mở rộng sang tất cả nền tảng nếu người dùng chỉ chỉ định một nền tảng.
    """
    q = (query or "").lower()
    picked: List[str] = []

    for m in _EXPLICIT_SITE_RE.finditer(q):
        dom = m.group(1).lower()
        for plat, target_dom in PLATFORM_SITE_MAP.items():
            if dom == target_dom or dom.endswith("." + target_dom):
                if plat not in picked:
                    picked.append(plat)

    keyword_map = (
        ("tiktok", r"\btiktok\b"),
        ("reddit", r"\breddit\b"),
        ("facebook", r"\b(?:facebook|fb)\b"),
        ("youtube", r"\b(?:youtube|yt)\b"),
        ("instagram", r"\b(?:instagram|ig)\b"),
    )
    for plat, pat in keyword_map:
        if re.search(pat, q) and plat not in picked:
            picked.append(plat)
    return picked


def _strip_platform_filler(query: str) -> str:
    """Bỏ từ khóa nền tảng & lệnh tìm kiếm dư thừa để câu `site:` sạch và chính xác."""
    q = _EXPLICIT_SITE_RE.sub("", query or "")
    q = re.sub(
        r"(?i)\b(?:tìm\s*kiếm|tìm|trên|ở|từ|bài\s+viết|video|thảo\s+luận|search|on|from|"
        r"tiktok|reddit|facebook|youtube|instagram|fb|ig|yt)\b",
        " ",
        q,
    )
    return re.sub(r"\s+", " ", q).strip(" ,.;:!?-")


def _domain_matches_platform(url: str, domain: str) -> bool:
    u_dom = source_verifier._domain_of(url)
    return bool(u_dom and (u_dom == domain or u_dom.endswith("." + domain)))


def _match_relevant_interest_keywords(clean_topic_query: str, interests: Optional[List[str]]) -> List[str]:
    """
    Chỉ bổ sung từ khóa từ sở thích khi truy vấn hiện tại CHUNG CHUNG hoặc thực sự trùng chủ đề.
    TUYỆT ĐỐI không ép sở thích cũ vào một chủ đề hoàn toàn mới.
    """
    if not interests:
        return []
    q_low = (clean_topic_query or "").lower().strip()
    generic_cues = ("tin tức", "mới nhất", "xu hướng", "trending", "có gì mới", "cập nhật", "thảo luận")
    is_generic = not q_low or (len(q_low.split()) <= 4 and any(g in q_low for g in generic_cues))
    matched: List[str] = []
    for raw_t in interests:
        t = str(raw_t or "").strip()
        if not t:
            continue
        t_low = t.lower()
        toks = [w for w in re.findall(r"[\wà-ỹ]{2,}", t_low)]
        if is_generic or any(tok in q_low for tok in toks):
            matched.append(t)
    return matched[:2]


def build_site_queries(
    query: str,
    *,
    platforms: Optional[List[str] | tuple[str, ...]] = None,
    interests: Optional[List[str]] = None,
    time_range: Optional[str] = None,
    user_key: str = "default",
) -> List[Dict[str, str]]:
    """
    Intelligent Query Builder:
    - Chuyển yêu cầu tự nhiên thành truy vấn `site:<domain> <keywords>`.
    - Loại bỏ PII/bí mật trước khi tạo truy vấn gửi ra ngoài.
    - Không lặp truy vấn; không tìm hết mọi nền tảng khi người dùng chỉ hỏi 1 nền tảng.
    """
    safe_q = adaptive_engine.sanitize_search_query_for_privacy(query, user_key=user_key)
    req_platforms = [p.lower() for p in (platforms or []) if str(p).lower() in PLATFORM_SITE_MAP]
    if not req_platforms:
        req_platforms = detect_requested_social_platforms(safe_q)
    if not req_platforms:
        req_platforms = ["reddit", "youtube"]

    core_kw = _strip_platform_filler(safe_q)
    rel_interests = _match_relevant_interest_keywords(core_kw, interests)
    if not core_kw and rel_interests:
        core_kw = rel_interests[0]
    elif core_kw and rel_interests and any(g in safe_q.lower() for g in ("dành cho tôi", "tôi quan tâm", "cá nhân")):
        for ri in rel_interests:
            if ri.lower() not in core_kw.lower():
                core_kw = f"{core_kw} {ri}".strip()

    if not core_kw:
        core_kw = safe_q.strip()

    year_hint = ""
    if time_range in ("day", "week", "month"):
        clk = system_clock.get_system_time_snapshot()
        yr = clk.get("year")
        if yr and str(yr) not in core_kw:
            year_hint = str(yr)

    built: List[Dict[str, str]] = []
    seen_q: set[str] = set()
    for plat in req_platforms:
        dom = PLATFORM_SITE_MAP[plat]
        q_str = f"site:{dom} {core_kw}" + (f" {year_hint}" if year_hint and plat in ("tiktok", "facebook", "instagram") else "")
        q_str = re.sub(r"\s+", " ", q_str).strip()
        norm_key = q_str.lower()
        if norm_key in seen_q:
            continue
        seen_q.add(norm_key)
        built.append({"platform": plat, "domain": dom, "query": q_str, "core_topic": core_kw})
    return built


def search_with_site_operator(
    query: str,
    *,
    platforms: Optional[List[str] | tuple[str, ...]] = None,
    max_per_platform: int = 3,
    time_range: Optional[str] = None,
    user_interests: Optional[List[str]] = None,
    user_key: str = "default",
) -> Dict[str, Any]:
    """
    Tìm kiếm mạng xã hội bằng toán tử `site:` qua Tavily/LangSearch/DuckDuckGo (tái sử dụng web_search).
    Trả về danh sách kết quả chuẩn hóa đủ trường:
    title, url, domain, platform, snippet, published_at, updated_at, retrieved_at,
    content_type, relevance, reliability, verification_status, access_mode.
    """
    clk = system_clock.get_system_time_snapshot()
    retrieved_at = clk.get("iso")
    plan_queries = build_site_queries(
        query,
        platforms=platforms,
        interests=user_interests,
        time_range=time_range,
        user_key=user_key,
    )
    if not plan_queries:
        return {"ok": False, "status": "no_results", "results": [], "queries": [], "retrieved_at": retrieved_at, "error": "Truy vấn trống."}

    all_records: List[Dict[str, Any]] = []

    def _run_one(item: Dict[str, str]) -> List[Dict[str, Any]]:
        plat = item["platform"]
        dom = item["domain"]
        q_site = item["query"]
        disp = _PLATFORM_DISPLAY.get(plat, plat.title())
        raw_hits: List[Dict[str, Any]] = []

        # Ưu tiên Tavily -> LangSearch -> DDGS (không trùng lặp engine tìm kiếm mới)
        if web_search._get_tavily_key():
            tv_hits, _ = web_search._tavily_search(
                q_site,
                max_results=max_per_platform + 1,
                prefer_vn_domains=False,
                time_range=time_range,
            )
            raw_hits.extend(tv_hits)
        if not raw_hits and web_search._get_langsearch_key():
            raw_hits.extend(
                web_search._langsearch_search(q_site, max_results=max_per_platform + 1, time_range=time_range)
            )
        if not raw_hits:
            try:
                tl_map = {"day": "d", "week": "w", "month": "m", "year": "y"}
                tl = tl_map.get(time_range or "")
                with DDGS(timeout=6) as ddgs:
                    try:
                        raw_hits.extend(list(ddgs.text(q_site, timelimit=tl, max_results=max_per_platform + 2)))
                    except TypeError:
                        raw_hits.extend(list(ddgs.text(q_site, max_results=max_per_platform + 2)))
            except Exception:
                pass

        out: List[Dict[str, Any]] = []
        for h in raw_hits:
            if not isinstance(h, dict):
                continue
            href = str(h.get("href") or h.get("url") or "").strip()
            if not _domain_matches_platform(href, dom):
                continue
            pub_raw = h.get("published_date") or h.get("published") or h.get("date")
            rec = source_verifier.build_verified_source_record(
                title=_clean_snippet(str(h.get("title") or ""), 160),
                source=dom,
                url=href,
                published_at=pub_raw,
                retrieved_at=retrieved_at,
                content_type="video" if plat in ("youtube", "tiktok") else "social",
                platform=disp,
                snippet=_clean_snippet(str(h.get("body") or h.get("snippet") or ""), 340),
                query=item["core_topic"],
                verified_content=False,
                extra={
                    "query_used": q_site,
                    "access_mode": "search_snippet",
                },
            )
            out.append(rec)
            if len(out) >= max_per_platform:
                break
        return out

    with ThreadPoolExecutor(max_workers=min(5, len(plan_queries))) as pool:
        futs = [pool.submit(_run_one, pq) for pq in plan_queries]
        for fut in as_completed(futs):
            try:
                all_records.extend(fut.result() or [])
            except Exception:
                continue

    deduped = source_verifier.deduplicate_sources(all_records)
    # Ưu tiên bài liên quan cao, có ngày xác thực rõ ràng
    deduped.sort(key=lambda r: (float(r.get("relevance") or 0), 1 if r.get("published_at") else 0), reverse=True)
    return {
        "ok": bool(deduped),
        "status": "ok" if deduped else "no_results",
        "results": deduped,
        "sources_count": len(deduped),
        "queries": [pq["query"] for pq in plan_queries],
        "platforms": [pq["platform"] for pq in plan_queries],
        "retrieved_at": retrieved_at,
        "error": None if deduped else "Không tìm thấy kết quả công khai phù hợp cho truy vấn site:.",
    }


def _clean_snippet(text: str, max_chars: int = 360) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) > max_chars:
        return cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def search_reddit(query: str, max_results: int = 4, sort: str = "relevance", time_range: str = "year") -> List[Dict[str, Any]]:
    """Tìm bài thảo luận công khai trên Reddit qua endpoint search.json chính thức."""
    q = (query or "").strip()
    if not q:
        return []
    url = "https://www.reddit.com/search.json"
    ok, _ = validate_outbound_url(url, resolve_dns=False)
    if not ok:
        return []

    t_param = time_range if time_range in ("hour", "day", "week", "month", "year", "all") else "year"
    results: List[Dict[str, Any]] = []
    try:
        resp = requests.get(
            url,
            params={"q": q, "sort": sort, "t": t_param, "limit": max(1, min(max_results + 2, 10))},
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
                created_utc = d.get("created_utc")
                pub_iso = source_verifier.parse_strict_date(created_utc)
                if title:
                    results.append(
                        source_verifier.build_verified_source_record(
                            title=title,
                            source=sub,
                            url=post_url,
                            published_at=pub_iso,
                            content_type="social",
                            platform="Reddit",
                            snippet=body or f"Thảo luận tại {sub} ({score} upvotes, {comments} bình luận).",
                            query=q,
                            extra={
                                "author": str(d.get("author") or ""),
                                "community": sub,
                                "engagement": f"{score} upvotes · {comments} bình luận",
                                "verified_metrics": {"upvotes": score, "comments": comments},
                            },
                        )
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
                source_verifier.build_verified_source_record(
                    title=_clean_snippet(str(it.get("title") or ""), 160),
                    source="reddit",
                    url=str(it.get("href") or ""),
                    published_at=it.get("published") or it.get("date"),
                    content_type="social",
                    platform="Reddit",
                    snippet=_clean_snippet(str(it.get("body") or ""), 340),
                    query=q,
                    extra={"author": "", "community": "reddit", "engagement": ""},
                )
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
                    source_verifier.build_verified_source_record(
                        title=title,
                        source="news.ycombinator.com",
                        url=hn_url,
                        published_at=h.get("created_at"),
                        content_type="social",
                        platform="Hacker News",
                        snippet=_clean_snippet(str(h.get("story_text") or h.get("url") or title), 300),
                        query=q,
                        extra={
                            "author": str(h.get("author") or ""),
                            "community": "news.ycombinator.com",
                            "engagement": f"{pts} điểm · {cmts} bình luận",
                            "verified_metrics": {"points": pts, "comments": cmts},
                        },
                    )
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
    platforms: Optional[tuple[str, ...]] = ("reddit", "youtube", "hackernews"),
    max_per_platform: int = 3,
    country: str = "",
    language: str = "",
    time_range: Optional[str] = None,
    topic: str = "",
    user_interests: Optional[List[str]] = None,
    user_key: str = "default",
) -> Dict[str, Any]:
    """
    Tìm kiếm thảo luận & xu hướng cộng đồng đa nền tảng (Reddit, YouTube, Hacker News,
    TikTok, Facebook, Instagram công khai qua toán tử `site:`).
    Có ghi rõ thời điểm thu thập (retrieved_at), chỉ số xác minh được, phân biệt
    kết quả snippet tìm kiếm với nội dung đã đọc trực tiếp và giới hạn nền tảng.
    """
    safe_q = adaptive_engine.sanitize_search_query_for_privacy((query or "").strip(), user_key=user_key)
    clk = system_clock.get_system_time_snapshot()
    retrieved_at = clk.get("iso")
    if not safe_q:
        return {"ok": False, "results": [], "context_text": "", "retrieved_at": retrieved_at, "error": "Từ khóa trống."}

    explicit_plats = detect_requested_social_platforms(safe_q)
    if explicit_plats:
        eff_platforms: tuple[str, ...] = tuple(explicit_plats)
    else:
        eff_platforms = tuple(p.lower() for p in (platforms or ("reddit", "youtube", "hackernews")))

    eff_query = " ".join(p for p in (safe_q, topic.strip(), country.strip()) if p).strip()
    limitations: List[str] = []
    if any(p in ("tiktok", "facebook", "instagram") for p in eff_platforms):
        limitations.append(
            "TikTok/Facebook/Instagram không cung cấp API xu hướng công khai miễn phí không đăng nhập; "
            "chỉ trả dữ liệu công khai lập chỉ mục được qua tìm kiếm (access_mode='search_snippet'), "
            "không có số liệu viral realtime toàn nền tảng."
        )

    site_queries_used: List[str] = []
    has_explicit_site = bool(_EXPLICIT_SITE_RE.search(safe_q))
    tasks: Dict[str, Any] = {}
    all_items: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        if has_explicit_site:
            site_res = search_with_site_operator(
                eff_query,
                platforms=eff_platforms,
                max_per_platform=max_per_platform,
                time_range=time_range,
                user_interests=user_interests,
                user_key=user_key,
            )
            all_items.extend(site_res.get("results") or [])
            site_queries_used.extend(site_res.get("queries") or [])
        else:
            if "reddit" in eff_platforms:
                tasks[pool.submit(search_reddit, _strip_platform_filler(eff_query) or eff_query, max_per_platform, "top" if time_range in ("day", "week") else "relevance", time_range or "year")] = "Reddit"
            if "youtube" in eff_platforms:
                tasks[pool.submit(search_youtube, _strip_platform_filler(eff_query) or eff_query, max_per_platform)] = "YouTube"
            if "hackernews" in eff_platforms:
                tasks[pool.submit(search_hackernews, _strip_platform_filler(eff_query) or eff_query, max_per_platform)] = "Hacker News"
            if "tiktok" in eff_platforms:
                tasks[pool.submit(video_search._ddgs_video_search_platform, _strip_platform_filler(eff_query) or eff_query, "tiktok", max_per_platform, time_range)] = "TikTok"
            site_only = [p for p in eff_platforms if p in ("facebook", "instagram")]
            if site_only:
                tasks[
                    pool.submit(
                        search_with_site_operator,
                        eff_query,
                        platforms=tuple(site_only),
                        max_per_platform=max_per_platform,
                        time_range=time_range,
                        user_interests=user_interests,
                        user_key=user_key,
                    )
                ] = "SiteSearch"

        for fut in as_completed(tasks):
            label = tasks[fut]
            try:
                out = fut.result()
                if label == "SiteSearch" and isinstance(out, dict):
                    all_items.extend(out.get("results") or [])
                    site_queries_used.extend(out.get("queries") or [])
                elif isinstance(out, list):
                    all_items.extend(out)
            except Exception:
                continue

        # Fallback site:tiktok.com nếu nhánh video_search trả rỗng
        if "tiktok" in eff_platforms and not any(str(i.get("platform") or "").lower() == "tiktok" for i in all_items):
            try:
                tk_fb = search_with_site_operator(
                    eff_query,
                    platforms=("tiktok",),
                    max_per_platform=max_per_platform,
                    time_range=time_range,
                    user_interests=user_interests,
                    user_key=user_key,
                )
                all_items.extend(tk_fb.get("results") or [])
                site_queries_used.extend(tk_fb.get("queries") or [])
            except Exception:
                pass

    # Chuẩn hóa mọi bản ghi (đảm bảo YouTube oEmbed cũng đủ trường domain/access_mode/published_at)
    normalized_items: List[Dict[str, Any]] = []
    for item in all_items:
        if not isinstance(item, dict):
            continue
        if "domain" not in item or "verification_status" not in item:
            item = source_verifier.build_verified_source_record(
                title=str(item.get("title") or ""),
                source=str(item.get("community") or item.get("platform") or ""),
                url=str(item.get("url") or ""),
                published_at=item.get("published_at"),
                retrieved_at=retrieved_at,
                content_type="video" if str(item.get("platform") or "").lower() in ("youtube", "tiktok") else "social",
                platform=str(item.get("platform") or "Social"),
                snippet=str(item.get("snippet") or ""),
                query=eff_query,
                extra={k: v for k, v in item.items() if k not in ("title", "url", "snippet", "published_at", "platform")},
            )
        normalized_items.append(item)

    all_items = source_verifier.deduplicate_sources(normalized_items)
    # Ưu tiên chủ đề khớp sở thích được phép (không loại bỏ các kết quả mới ngoài sở thích)
    if user_interests:
        rel_kw = _match_relevant_interest_keywords(eff_query, user_interests)
        if rel_kw:
            low_kws = [k.lower() for k in rel_kw]
            all_items.sort(
                key=lambda r: (
                    1 if any(k in f"{r.get('title','')} {r.get('snippet','')}".lower() for k in low_kws) else 0,
                    float(r.get("relevance") or 0),
                ),
                reverse=True,
            )

    if not all_items:
        return {
            "ok": False,
            "status": "no_results",
            "results": [],
            "sources_count": 0,
            "queries": site_queries_used,
            "retrieved_at": retrieved_at,
            "limitations": limitations,
            "context_text": "",
            "error": "Không tìm thấy thảo luận/xu hướng cộng đồng phù hợp.",
        }

    blocks: List[str] = []
    for idx, item in enumerate(all_items, start=1):
        pub_lbl = item.get("display_published_at") or source_verifier.UNKNOWN_DATE_LABEL
        mode_lbl = "đã đọc trang" if item.get("access_mode") == "page_read" else "trích đoạn tìm kiếm"
        meta = " | ".join(
            p for p in (
                item.get("platform"),
                item.get("domain"),
                item.get("community"),
                item.get("engagement"),
                f"Ngày phát hành: {pub_lbl}",
                mode_lbl,
            ) if p
        )
        blocks.append(
            f"[Cộng đồng {idx}] {item['title']}\n"
            f"Nền tảng: {meta}\n"
            f"URL: {item['url']}\n"
            f"Tóm tắt: {item['snippet']}"
        )

    limit_note = ("\nGiới hạn dữ liệu: " + " ".join(limitations)) if limitations else ""
    context_text = (
        f"Dữ liệu thảo luận cộng đồng (Thời điểm thu thập: {retrieved_at or 'không rõ'} — "
        "Lưu ý: Đây là quan điểm/dữ liệu công khai trên mạng xã hội, KHÔNG tự tuyên bố là 'viral' nếu thiếu chỉ số xác minh):"
        f"{limit_note}\n\n"
        + "\n\n".join(blocks)
    )
    return {
        "ok": True,
        "status": "ok",
        "results": all_items,
        "sources_count": len(all_items),
        "queries": site_queries_used,
        "retrieved_at": retrieved_at,
        "filters": {"country": country, "language": language, "time_range": time_range, "topic": topic, "platforms": list(eff_platforms)},
        "limitations": limitations,
        "context_text": context_text,
        "error": None,
    }
