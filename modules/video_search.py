from __future__ import annotations

"""
modules/video_search.py
Tìm kiếm video công khai thực tế từ YouTube, TikTok, Facebook, Instagram (Giai đoạn 7):
- Chỉ trả về đường dẫn video trực tiếp (KHÔNG trả về bài blog/bài viết nói về video).
- YouTube: ưu tiên YouTube Data API v3 nếu có `YOUTUBE_API_KEY`; nếu không, dùng tìm kiếm công khai
  + YouTube oEmbed chính thức (trích xuất tên video, kênh thực) + kiểm tra phụ đề/transcript nếu có.
- TikTok / Facebook / Instagram: tìm kiếm đường dẫn video công khai (tiktok.com/@.../video/,
  facebook.com/.../videos/ hoặc /reel/, instagram.com/reel/ hoặc /p/) qua nguồn công khai hợp lệ;
  tuyệt đối KHÔNG vượt cơ chế bảo mật/đăng nhập, KHÔNG bịa lượt xem/lượt thích/ngày phát hành.
- Nếu không truy cập được transcript, KHÔNG bao giờ khẳng định đã xem video.
- Nếu không có kết quả, trả rõ trạng thái `no_results` và danh sách rỗng.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
import html as html_lib
import json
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

from modules import config, source_verifier, system_clock
from modules.security import validate_outbound_url

_HEADERS = {
    "User-Agent": "VTUS-AI-VideoSearch/1.0 (+https://github.com/tranvan171901-alt/VTUS_AI_WEBSITE)",
    "Accept": "application/json, text/plain, */*",
}

_YT_URL_RE = re.compile(r"https?://(?:www\.|m\.)?(?:youtube\.com/watch\?[^\s]*v=([A-Za-z0-9_-]{11})|youtu\.be/([A-Za-z0-9_-]{11})|youtube\.com/shorts/([A-Za-z0-9_-]{11}))", re.IGNORECASE)
_TIKTOK_VIDEO_RE = re.compile(r"https?://(?:www\.|vm\.)?tiktok\.com/@[^/\s]+/video/\d+", re.IGNORECASE)
_FB_VIDEO_RE = re.compile(r"https?://(?:www\.|m\.|web\.)?(?:facebook\.com/(?:[^/\s]+/videos/\d+|reel/\d+|watch/\?v=\d+)|fb\.watch/[A-Za-z0-9_-]+)", re.IGNORECASE)
_IG_VIDEO_RE = re.compile(r"https?://(?:www\.)?instagram\.com/(?:reel|reels|p|tv)/[A-Za-z0-9_-]+", re.IGNORECASE)

_PLATFORM_LIMIT_NOTES: Dict[str, str] = {
    "youtube": "Dùng YouTube Data API v3 (nếu có YOUTUBE_API_KEY) hoặc tìm kiếm công khai + oEmbed (có thể không trả ngày xuất bản/lượt xem nếu không có API key).",
    "tiktok": "TikTok hạn chế truy cập trực tiếp không đăng nhập; chỉ trả các URL video công khai lập chỉ mục được, có thể thiếu ngày phát hành/lượt xem.",
    "facebook": "Facebook hạn chế API video công khai; chỉ trả các URL video/reel công khai tìm được, không đọc nội dung sau đăng nhập.",
    "instagram": "Instagram hạn chế API công khai; chỉ trả các URL reel/post công khai tìm được, không đọc nội dung sau đăng nhập.",
}


def _clean_text(text: str, max_chars: int = 240) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if len(cleaned) > max_chars:
        return cleaned[:max_chars].rsplit(" ", 1)[0] + "..."
    return cleaned


def extract_youtube_video_id(url: str) -> Optional[str]:
    m = _YT_URL_RE.search(url or "")
    if not m:
        return None
    return m.group(1) or m.group(2) or m.group(3)


def is_direct_video_url(url: str, platform: Optional[str] = None) -> bool:
    u = (url or "").strip()
    if not u:
        return False
    p = (platform or "").lower()
    if p == "youtube":
        return bool(_YT_URL_RE.search(u))
    if p == "tiktok":
        return bool(_TIKTOK_VIDEO_RE.search(u))
    if p == "facebook":
        return bool(_FB_VIDEO_RE.search(u))
    if p == "instagram":
        return bool(_IG_VIDEO_RE.search(u))
    return bool(
        _YT_URL_RE.search(u)
        or _TIKTOK_VIDEO_RE.search(u)
        or _FB_VIDEO_RE.search(u)
        or _IG_VIDEO_RE.search(u)
    )


def fetch_youtube_transcript(video_id: str, languages: tuple[str, ...] = ("vi", "en")) -> Dict[str, Any]:
    """Lấy phụ đề/transcript YouTube nếu thư viện & nguồn phụ đề cho phép (không giả lập)."""
    if not video_id:
        return {"ok": False, "transcript": "", "reason": "Thiếu video_id."}
    try:
        from youtube_transcript_api import YouTubeTranscriptApi  # type: ignore

        entries = YouTubeTranscriptApi.get_transcript(video_id, languages=list(languages))
        text = " ".join(str(e.get("text") or "").strip() for e in entries if isinstance(e, dict))
        text = _clean_text(text, max_chars=2400)
        return {"ok": bool(text), "transcript": text, "reason": "" if text else "Video không có phụ đề."}
    except ImportError:
        return {"ok": False, "transcript": "", "reason": "Chưa cài youtube-transcript-api (chỉ có tiêu đề/mô tả)."}
    except Exception as exc:
        return {"ok": False, "transcript": "", "reason": f"Không truy cập được phụ đề: {type(exc).__name__}"}


def _enrich_youtube_oembed(url: str) -> Dict[str, str]:
    oembed = f"https://www.youtube.com/oembed?url={urllib.parse.quote(url, safe='')}&format=json"
    ok, _ = validate_outbound_url(oembed, resolve_dns=False)
    if not ok:
        return {}
    try:
        resp = requests.get(oembed, headers=_HEADERS, timeout=4)
        if resp.status_code == 200:
            data = resp.json() or {}
            return {
                "title": _clean_text(str(data.get("title") or ""), 180),
                "author": str(data.get("author_name") or "").strip(),
            }
    except Exception:
        pass
    return {}


def _search_youtube_api_v3(query: str, max_results: int, time_range: Optional[str]) -> List[Dict[str, Any]]:
    api_key = config.get_youtube_api_key()
    if not api_key:
        return []
    params: Dict[str, Any] = {
        "part": "snippet",
        "q": query,
        "type": "video",
        "maxResults": max(1, min(max_results, 15)),
        "order": "date" if time_range in ("day", "week") else "relevance",
        "key": api_key,
    }
    if time_range in ("day", "week", "month", "year"):
        days_map = {"day": 1, "week": 7, "month": 30, "year": 365}
        cutoff = datetime.now(timezone.utc) - timedelta(days=days_map[time_range])
        params["publishedAfter"] = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        resp = requests.get("https://www.googleapis.com/youtube/v3/search", params=params, timeout=8)
        if resp.status_code != 200:
            return []
        items = (resp.json() or {}).get("items") or []
        if not items and "publishedAfter" in params:
            # Nếu khung thời gian chặt không có video nào, thử lại không lọc publishedAfter
            # nhưng vẫn giữ nguyên ngày xuất bản thật do YouTube trả về (không bao giờ bịa ngày).
            fallback_params = {k: v for k, v in params.items() if k != "publishedAfter"}
            fallback_params["order"] = "relevance"
            r2 = requests.get("https://www.googleapis.com/youtube/v3/search", params=fallback_params, timeout=8)
            if r2.status_code == 200:
                items = (r2.json() or {}).get("items") or []
        vid_ids: List[str] = []
        raw_map: Dict[str, Dict[str, Any]] = {}
        for it in items:
            vid = str(((it.get("id") or {}).get("videoId")) or "").strip()
            sn = it.get("snippet") or {}
            if not vid:
                continue
            vid_ids.append(vid)
            raw_map[vid] = {
                "title": _clean_text(html_lib.unescape(str(sn.get("title") or "")), 180),
                "channel": html_lib.unescape(str(sn.get("channelTitle") or "")).strip(),
                "published_at": sn.get("publishedAt"),
                "description": _clean_text(html_lib.unescape(str(sn.get("description") or "")), 320),
            }
        # Bổ sung thống kê lượt xem/lượt thích & thời lượng thực (1 quota unit)
        stats_map: Dict[str, Dict[str, Any]] = {}
        dur_map: Dict[str, str] = {}
        if vid_ids:
            try:
                sr = requests.get(
                    "https://www.googleapis.com/youtube/v3/videos",
                    params={"part": "statistics,contentDetails", "id": ",".join(vid_ids), "key": api_key},
                    timeout=6,
                )
                if sr.status_code == 200:
                    for sit in (sr.json() or {}).get("items") or []:
                        sid = str(sit.get("id") or "")
                        stats_map[sid] = sit.get("statistics") or {}
                        dur = str((sit.get("contentDetails") or {}).get("duration") or "").strip()
                        if dur:
                            dur_map[sid] = dur
            except Exception:
                pass

        out: List[Dict[str, Any]] = []
        for vid in vid_ids:
            info = raw_map[vid]
            st_d = stats_map.get(vid) or {}
            url = f"https://www.youtube.com/watch?v={vid}"
            out.append(
                source_verifier.build_verified_source_record(
                    title=info["title"],
                    source=info["channel"] or "YouTube",
                    url=url,
                    published_at=info["published_at"],
                    content_type="video",
                    platform="youtube",
                    snippet=info["description"],
                    query=query,
                    verified_content=bool(info["published_at"]),
                    verified_via_api=bool(info["published_at"]),
                    extra={
                        "channel": info["channel"] or None,
                        "video_id": vid,
                        "duration": dur_map.get(vid) or None,
                        "views": int(st_d["viewCount"]) if str(st_d.get("viewCount") or "").isdigit() else None,
                        "likes": int(st_d["likeCount"]) if str(st_d.get("likeCount") or "").isdigit() else None,
                        "transcript_available": False,
                        "access_note": "Truy xuất qua YouTube Data API v3 chính thức (ngày phát hành & chỉ số xác thực; chưa tải transcript).",
                    },
                )
            )
        return out
    except Exception:
        return []


def _search_youtube_public_html(query: str, max_results: int) -> List[Dict[str, Any]]:
    """
    Fallback miễn phí không cần API key: đọc trang kết quả công khai youtube.com/results
    và trích xuất `videoRenderer` thật từ JSON `ytInitialData` (không đăng nhập, không bịa dữ liệu).
    Lưu ý: YouTube chỉ trả chuỗi tương đối ('2 days ago'), không trả timestamp ISO xác thực ở đây,
    nên giữ published_at=None -> hiển thị đúng 'không rõ ngày phát hành' kèm ghi chú raw_published_hint.
    """
    url = f"https://www.youtube.com/results?search_query={urllib.parse.quote(query)}"
    ok, _ = validate_outbound_url(url, resolve_dns=False)
    if not ok:
        return []
    out: List[Dict[str, Any]] = []
    try:
        resp = requests.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
                "Accept-Language": "en-US,en;q=0.9,vi;q=0.8",
            },
            timeout=8,
        )
        if resp.status_code != 200:
            return []
        m = re.search(r"var\s+ytInitialData\s*=\s*(\{.*?\})\s*;\s*</script>", resp.text, re.DOTALL)
        if not m:
            return []
        data = json.loads(m.group(1))
        sections = (
            (((data.get("contents") or {}).get("twoColumnSearchResultsRenderer") or {}).get("primaryContents") or {})
            .get("sectionListRenderer", {})
            .get("contents", [])
        )
        for sec in sections:
            items = ((sec.get("itemSectionRenderer") or {}).get("contents")) or []
            for item in items:
                vr = item.get("videoRenderer") if isinstance(item, dict) else None
                if not isinstance(vr, dict):
                    continue
                vid = str(vr.get("videoId") or "").strip()
                if not vid:
                    continue
                title_runs = ((vr.get("title") or {}).get("runs")) or []
                title = _clean_text("".join(str(r.get("text") or "") for r in title_runs), 180)
                owner_runs = ((vr.get("ownerText") or {}).get("runs")) or []
                channel = "".join(str(r.get("text") or "") for r in owner_runs).strip()
                pub_hint = str((vr.get("publishedTimeText") or {}).get("simpleText") or "").strip()
                view_txt = str((vr.get("viewCountText") or {}).get("simpleText") or "").strip()
                views_digits = re.sub(r"\D+", "", view_txt)
                views_val = int(views_digits) if views_digits else None
                sn_runs = (((vr.get("detailedMetadataSnippets") or [{}])[0] or {}).get("snippetText") or {}).get("runs") or []
                desc = _clean_text("".join(str(r.get("text") or "") for r in sn_runs), 300)
                note = "Truy xuất từ trang kết quả công khai YouTube (chưa xem video / chưa tải transcript)."
                if pub_hint:
                    note += f" YouTube hiển thị tương đối: '{pub_hint}' (chưa có ngày ISO xác thực)."
                out.append(
                    source_verifier.build_verified_source_record(
                        title=title or f"YouTube Video {vid}",
                        source=channel or "YouTube",
                        url=f"https://www.youtube.com/watch?v={vid}",
                        published_at=None,
                        content_type="video",
                        platform="youtube",
                        snippet=desc,
                        query=query,
                        verified_content=False,
                        extra={
                            "channel": channel or None,
                            "video_id": vid,
                            "views": views_val,
                            "likes": None,
                            "relative_time_hint": pub_hint or None,
                            "transcript_available": False,
                            "access_note": note,
                        },
                    )
                )
                if len(out) >= max_results:
                    return out
    except Exception:
        return out
    return out


def _run_one_youtube_chain(query: str, per_plat: int, time_range: Optional[str]) -> List[Dict[str, Any]]:
    api_hits = _search_youtube_api_v3(query, max_results=per_plat, time_range=time_range)
    if api_hits:
        return api_hits
    pub_hits = _search_youtube_public_html(query, max_results=per_plat)
    if pub_hits:
        return pub_hits
    return _ddgs_video_search_platform(query, "youtube", max_results=per_plat, time_range=time_range)


def _ddgs_video_search_platform(
    query: str,
    platform: str,
    max_results: int,
    time_range: Optional[str] = None,
) -> List[Dict[str, Any]]:
    site_map = {
        "youtube": "site:youtube.com/watch",
        "tiktok": "site:tiktok.com",
        "facebook": "site:facebook.com",
        "instagram": "site:instagram.com/reel",
    }
    site_prefix = site_map.get(platform)
    if not site_prefix:
        return []
    tl = {"day": "d", "week": "w", "month": "m", "year": "y"}.get(time_range or "")
    out: List[Dict[str, Any]] = []
    try:
        with DDGS(timeout=7) as ddgs:
            # Ưu tiên ddgs.videos cho YouTube để có thêm dữ liệu thực (published, channel, views)
            if platform == "youtube" and hasattr(ddgs, "videos"):
                try:
                    v_items = list(ddgs.videos(query, timelimit=tl, max_results=max_results + 4))
                    for it in v_items:
                        if not isinstance(it, dict):
                            continue
                        href = str(it.get("content") or it.get("href") or it.get("url") or "").strip()
                        if not is_direct_video_url(href, "youtube"):
                            continue
                        vid = extract_youtube_video_id(href)
                        stats = it.get("statistics") if isinstance(it.get("statistics"), dict) else {}
                        views_raw = stats.get("viewCount")
                        pub_raw = it.get("published")
                        rec = source_verifier.build_verified_source_record(
                            title=_clean_text(str(it.get("title") or ""), 180),
                            source=str(it.get("uploader") or "YouTube"),
                            url=href,
                            published_at=pub_raw,
                            content_type="video",
                            platform="youtube",
                            snippet=_clean_text(str(it.get("description") or ""), 320),
                            query=query,
                            verified_content=bool(source_verifier.parse_strict_date(pub_raw)),
                            extra={
                                "channel": str(it.get("uploader") or "") or None,
                                "video_id": vid,
                                "views": int(views_raw) if isinstance(views_raw, (int, float)) else None,
                                "likes": None,
                                "transcript_available": False,
                                "access_note": "Chỉ đọc siêu dữ liệu công khai (chưa xem nội dung video / chưa tải transcript).",
                            },
                        )
                        out.append(rec)
                        if len(out) >= max_results:
                            return out
                except Exception:
                    pass

            items = list(ddgs.text(f"{site_prefix} {query}", timelimit=tl, max_results=max_results + 8))
            for it in items:
                if not isinstance(it, dict):
                    continue
                href = str(it.get("href") or "").strip()
                if not is_direct_video_url(href, platform):
                    continue
                title = _clean_text(str(it.get("title") or ""), 180)
                channel = ""
                vid = extract_youtube_video_id(href) if platform == "youtube" else None
                if platform == "youtube":
                    oe = _enrich_youtube_oembed(href)
                    title = oe.get("title") or title
                    channel = oe.get("author") or ""
                elif platform == "tiktok":
                    m_ch = re.search(r"tiktok\.com/(@[^/?#]+)", href, re.IGNORECASE)
                    channel = m_ch.group(1) if m_ch else ""

                pub_raw = it.get("published") or it.get("date")
                out.append(
                    source_verifier.build_verified_source_record(
                        title=title or f"Video {platform.title()}",
                        source=channel or platform.title(),
                        url=href,
                        published_at=pub_raw,
                        content_type="video",
                        platform=platform,
                        snippet=_clean_text(str(it.get("body") or ""), 300),
                        query=query,
                        verified_content=False,
                        extra={
                            "channel": channel or None,
                            "video_id": vid,
                            "views": None,
                            "likes": None,
                            "transcript_available": False,
                            "access_note": "Chỉ đọc được siêu dữ liệu tìm kiếm công khai; chưa xem video hoặc transcript.",
                        },
                    )
                )
                if len(out) >= max_results:
                    break
    except Exception:
        return out
    return out


def search_videos(
    query: str,
    *,
    platforms: tuple[str, ...] = ("youtube", "tiktok", "facebook", "instagram"),
    max_results: int = 10,
    time_range: Optional[str] = None,
    include_transcript_top: int = 0,
) -> Dict[str, Any]:
    """
    Tìm kiếm video trực tiếp trên các nền tảng công khai hợp lệ.
    Trả rõ status: 'ok' | 'no_results' | 'error'.
    """
    q = (query or "").strip()
    clk = system_clock.get_system_time_snapshot()
    retrieved_at = clk.get("iso")
    if not q:
        return {
            "ok": False,
            "status": "error",
            "videos": [],
            "retrieved_at": retrieved_at,
            "limitations": [],
            "context_text": "",
            "error": "Từ khóa tìm kiếm video trống.",
        }

    eff_platforms = tuple(p.lower() for p in platforms if p.lower() in _PLATFORM_LIMIT_NOTES) or ("youtube",)
    per_plat = max(1, max_results if len(eff_platforms) == 1 else max(2, (max_results + len(eff_platforms) - 1) // len(eff_platforms)))

    all_videos: List[Dict[str, Any]] = []
    limitations: List[str] = [_PLATFORM_LIMIT_NOTES[p] for p in eff_platforms]

    def _run_one(plat: str) -> List[Dict[str, Any]]:
        if plat == "youtube":
            return _run_one_youtube_chain(q, per_plat, time_range)
        return _ddgs_video_search_platform(q, plat, max_results=per_plat, time_range=time_range)

    with ThreadPoolExecutor(max_workers=min(4, len(eff_platforms))) as pool:
        futs = [pool.submit(_run_one, p) for p in eff_platforms]
        for fut in as_completed(futs):
            try:
                all_videos.extend(fut.result() or [])
            except Exception:
                continue

    deduped = source_verifier.deduplicate_sources(all_videos)[:max_results]

    if include_transcript_top > 0:
        for v in deduped[:include_transcript_top]:
            if v.get("platform") == "youtube" and v.get("video_id"):
                tr = fetch_youtube_transcript(str(v["video_id"]))
                if tr.get("ok"):
                    v["transcript_available"] = True
                    v["transcript_excerpt"] = tr["transcript"]
                    v["access_note"] = "Đã lấy được phụ đề/transcript YouTube công khai."

    if not deduped:
        return {
            "ok": False,
            "status": "no_results",
            "videos": [],
            "retrieved_at": retrieved_at,
            "limitations": limitations,
            "context_text": (
                f"Không tìm thấy video công khai trực tiếp nào phù hợp cho '{q}' "
                f"trên {', '.join(eff_platforms)} (thời điểm kiểm tra: {retrieved_at or 'không rõ'}). "
                "Tuyệt đối KHÔNG được tự tạo tên video, kênh hay đường dẫn giả."
            ),
            "error": f"Không tìm thấy video phù hợp trên {', '.join(eff_platforms)}.",
        }

    blocks: List[str] = [
        f"[KẾT QUẢ VIDEO CÔNG KHAI — Thời điểm thu thập: {retrieved_at or 'không rõ'}]",
        "LƯU Ý BẮT BUỘC: Chỉ trình bày các video liệt kê bên dưới; nếu chưa có transcript, KHÔNG được tuyên bố đã xem nội dung video.",
    ]
    for idx, v in enumerate(deduped, start=1):
        meta_bits = [
            f"Nền tảng: {v['platform'].upper()}",
            f"Kênh/Người đăng: {v.get('channel') or 'không rõ'}",
            f"Ngày phát hành: {v['display_published_at']}",
        ]
        if v.get("views") is not None:
            meta_bits.append(f"Lượt xem: {v['views']}")
        if v.get("likes") is not None:
            meta_bits.append(f"Lượt thích: {v['likes']}")
        block = (
            f"[Video {idx}] {v['title']}\n"
            + " | ".join(meta_bits)
            + f"\nURL: {v['url']}\n"
            + f"Mô tả: {v.get('snippet') or '(không có mô tả)'}\n"
            + f"Trạng thái truy cập: {v.get('access_note')}"
        )
        if v.get("transcript_excerpt"):
            block += f"\nPhụ đề trích đoạn: {v['transcript_excerpt']}"
        blocks.append(block)

    return {
        "ok": True,
        "status": "ok",
        "videos": deduped,
        "count": len(deduped),
        "retrieved_at": retrieved_at,
        "limitations": limitations,
        "context_text": "\n\n---\n\n".join(blocks),
        "error": None,
    }
