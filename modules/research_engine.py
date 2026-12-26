from __future__ import annotations

"""
modules/research_engine.py
Autonomous Research Engine & Specialized Research Agents cho VTUS AI (Giai đoạn 7):
- Chỉ kích hoạt các Agent thực sự cần thiết cho từng câu hỏi:
  * search_agent: tìm web/tài liệu gốc
  * news_agent: tìm tin tức theo khoảng thời gian (24h/tuần/tháng)
  * video_agent: tìm video trực tiếp trên YouTube/TikTok/Facebook/Instagram
  * social_agent: tìm xu hướng/thảo luận cộng đồng
  * verification_agent: chuẩn hóa 12 trường, lọc trùng, phát hiện mâu thuẫn & tách giai đoạn năm
  * research_agent: tổng hợp gói bằng chứng thống nhất cho LLM qua Central Router.
- Tuyệt đối không bịa nguồn, không bịa ngày phát hành, không giả lập đã xem video.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import re
from typing import Any, Dict, List, Optional, Tuple

from modules import adaptive_engine, social_search, source_verifier, system_clock, video_search, web_search

_VIDEO_INTENT_RE = re.compile(
    r"\b(?:video|clip|shorts?|reel|reels|youtube|tiktok|xem\s+video|tìm\s+video)\b",
    re.IGNORECASE,
)
_SOCIAL_TREND_RE = re.compile(
    r"\b(?:xu\s+hướng|trending|trend|hashtag|viral|lan\s+truyền|cộng\s+đồng|reddit|hacker\s*news|tiktok|facebook|instagram)\b|\bsite\s*:\s*(?:www\.)?(?:reddit|tiktok|facebook|youtube|instagram)\.com",
    re.IGNORECASE,
)
_NEWS_INTENT_RE = re.compile(
    r"\b(?:tin\s*tức|news|mới\s+nhất|hôm\s+nay|24\s*giờ|24h|sự\s+kiện|thời\s+sự|vừa\s+ra\s+mắt|phát\s+hành)\b",
    re.IGNORECASE,
)
_ERA_COMPARE_RE = re.compile(
    r"(?:so\s+sánh|khác\s+nhau|từ)\b.{0,50}\b(202[0-5])\b.{0,40}\b(?:với|đến|và|hiện\s+tại|hiện\s+nay|nay|202[6-9])\b",
    re.IGNORECASE,
)


def parse_requested_video_count(query: str, default: int = 5) -> int:
    m = re.search(r"\b(\d{1,2})\s*(?:video|clip|reel)\b", query or "", re.IGNORECASE)
    if m:
        return max(1, min(int(m.group(1)), 15))
    return default


def detect_video_platforms(query: str) -> Tuple[str, ...]:
    q = (query or "").lower()
    picked: List[str] = []
    if "youtube" in q or "yt" in q:
        picked.append("youtube")
    if "tiktok" in q:
        picked.append("tiktok")
    if "facebook" in q or "fb " in q:
        picked.append("facebook")
    if "instagram" in q or "ig " in q:
        picked.append("instagram")
    return tuple(picked) if picked else ("youtube", "tiktok")


def is_video_search_query(query: str) -> bool:
    return bool(_VIDEO_INTENT_RE.search(query or ""))


def is_social_trend_query(query: str) -> bool:
    return bool(_SOCIAL_TREND_RE.search(query or ""))


def detect_era_comparison(query: str) -> Optional[Tuple[int, int]]:
    """Phát hiện yêu cầu so sánh hai giai đoạn năm (vd: 2024 vs hiện tại)."""
    m = _ERA_COMPARE_RE.search(query or "")
    if not m:
        return None
    hist_yr = int(m.group(1))
    clk = system_clock.get_system_time_snapshot()
    cur_yr = int(clk.get("year") or 2026)
    if hist_yr < cur_yr:
        return hist_yr, cur_yr
    return None


def plan_research_agents(query: str, *, will_web_search: bool = False) -> Dict[str, Any]:
    """Chọn đúng tập Agent nghiên cứu cần chạy (không gọi thừa Agent)."""
    q = (query or "").strip()
    want_video = is_video_search_query(q)
    want_social = is_social_trend_query(q)
    want_news = bool(_NEWS_INTENT_RE.search(q))
    era_cmp = detect_era_comparison(q)

    agents: List[str] = []
    if will_web_search and not want_video:
        agents.append("news_agent" if want_news else "search_agent")
    elif era_cmp:
        agents.append("search_agent")
    if want_video:
        agents.append("video_agent")
    if want_social:
        agents.append("social_agent")
    if agents:
        agents.append("verification_agent")
        agents.append("research_agent")

    return {
        "agents": agents,
        "want_video": want_video,
        "want_social": want_social,
        "want_news": want_news,
        "era_comparison": era_cmp,
        "video_platforms": detect_video_platforms(q) if want_video else (),
        "video_count": parse_requested_video_count(q, default=5) if want_video else 0,
    }


def run_autonomous_research(
    query: str,
    *,
    queries_used: Optional[List[str]] = None,
    will_web_search: bool = True,
    deep_research: bool = False,
    max_web_results: int = 5,
    time_range: Optional[str] = None,
    user_key: str = "default",
    user_interests: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Thực thi quy trình nghiên cứu tự chủ nhiều Agent song song, tích hợp cá nhân hóa
    an toàn (chỉ đọc sở thích được phép, không để sở thích cũ lấn át chủ đề mới).
    Phân biệt rõ trạng thái: 'ok' | 'no_results' | 'unverified' | 'timeout' | 'error'.
    """
    q = adaptive_engine.sanitize_search_query_for_privacy((query or "").strip(), user_key=user_key)
    eff_interests = list(user_interests) if user_interests is not None else adaptive_engine.get_enabled_interest_topics(user_key=user_key)
    clk = system_clock.get_system_time_snapshot()
    retrieved_at = clk.get("iso")
    plan = plan_research_agents(q, will_web_search=will_web_search)
    eff_time_range = time_range or ("day" if "24" in q.lower() else web_search.detect_time_range(q))

    web_items: List[Dict[str, Any]] = []
    video_items: List[Dict[str, Any]] = []
    social_items: List[Dict[str, Any]] = []
    context_sections: List[str] = []
    limitations: List[str] = []
    status_flags: Dict[str, str] = {}

    tasks: Dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        if "search_agent" in plan["agents"] or "news_agent" in plan["agents"]:
            tasks["web"] = pool.submit(
                web_search.search_web,
                q,
                max_results=max_web_results,
                deep_read=deep_research or plan["want_news"],
                queries=queries_used,
                recency=eff_time_range,
            )
        if plan["want_video"]:
            tasks["video"] = pool.submit(
                video_search.search_videos,
                q,
                platforms=plan["video_platforms"],
                max_results=plan["video_count"],
                time_range=eff_time_range,
                include_transcript_top=1 if deep_research else 0,
            )
        if plan["want_social"]:
            req_soc = social_search.detect_requested_social_platforms(q)
            soc_plats: List[str] = req_soc if req_soc else ["reddit", "hackernews"]
            tasks["social"] = pool.submit(
                social_search.search_social,
                q,
                platforms=tuple(soc_plats),
                max_per_platform=3,
                time_range=eff_time_range,
                user_interests=eff_interests,
                user_key=user_key,
            )

        for key, fut in tasks.items():
            try:
                res = fut.result(timeout=28)
            except TimeoutError:
                status_flags[key] = "timeout"
                limitations.append(f"Tác vụ {key} quá thời gian chờ (timeout).")
                continue
            except Exception as exc:
                status_flags[key] = "error"
                limitations.append(f"Tác vụ {key} gặp lỗi: {type(exc).__name__}.")
                continue

            if key == "web":
                status_flags["web"] = str(res.get("status") or ("ok" if res.get("ok") else "no_results"))
                if res.get("ok"):
                    web_items = list(res.get("results") or [])
                    context_sections.append(str(res.get("context_text") or ""))
                elif res.get("error"):
                    limitations.append(str(res["error"]))
            elif key == "video":
                status_flags["video"] = str(res.get("status") or ("ok" if res.get("ok") else "no_results"))
                limitations.extend(res.get("limitations") or [])
                if res.get("ok"):
                    video_items = list(res.get("videos") or [])
                context_sections.append(str(res.get("context_text") or ""))
            elif key == "social":
                status_flags["social"] = str(res.get("status") or ("ok" if res.get("ok") else "no_results"))
                limitations.extend(res.get("limitations") or [])
                if res.get("ok"):
                    social_items = list(res.get("results") or [])
                    context_sections.append(str(res.get("context_text") or ""))

    all_records = source_verifier.deduplicate_sources(web_items + video_items + social_items)
    conflicts = source_verifier.detect_source_contradictions(all_records)

    era_note = ""
    if plan["era_comparison"]:
        hist_yr, cur_yr = plan["era_comparison"]
        buckets = source_verifier.partition_sources_by_era(
            all_records, historical_year=hist_yr, current_year=cur_yr
        )
        era_note = (
            f"[PHÂN TÁCH GIAI ĐOẠN BẮT BUỘC: {hist_yr} vs {cur_yr}]\n"
            f"- Nhóm dữ liệu năm {hist_yr}: {len(buckets['historical'])} nguồn.\n"
            f"- Nhóm dữ liệu năm {cur_yr}: {len(buckets['current'])} nguồn.\n"
            f"- Nguồn không rõ năm / năm khác: {len(buckets['undated_or_other'])} nguồn.\n"
            f"Trình bày thành HAI MỤC RIÊNG BIỆT (Giai đoạn {hist_yr} và Giai đoạn {cur_yr}); cấm trộn dữ liệu."
        )
        context_sections.append(era_note)

    if conflicts:
        c_text = "[KIỂM CHỨNG NGUỒN — MÂU THUẪN PHÁT HIỆN]\n" + "\n".join(
            f"- {c['source_a']} ({c['date_a']}) ≠ {c['source_b']} ({c['date_b']}): {c['reason']}"
            for c in conflicts[:4]
        )
        context_sections.append(c_text)

    if all_records:
        overall_status = "ok"
        if all(r.get("published_at") is None for r in all_records) and eff_time_range:
            overall_status = "unverified"
    elif "timeout" in status_flags.values():
        overall_status = "timeout"
    elif "error" in status_flags.values():
        overall_status = "error"
    else:
        overall_status = "no_results"

    return {
        "ok": bool(all_records),
        "status": overall_status,
        "status_by_channel": status_flags,
        "agents_used": plan["agents"],
        "retrieved_at": retrieved_at,
        "web_results": web_items,
        "video_results": video_items,
        "social_results": social_items,
        "all_sources": all_records,
        "conflicts": conflicts,
        "limitations": list(dict.fromkeys(limitations)),
        "context_text": "\n\n====================\n\n".join(s for s in context_sections if s.strip()),
    }
