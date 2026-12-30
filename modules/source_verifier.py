from __future__ import annotations

"""
modules/source_verifier.py
Quản lý ngày tháng nghiêm ngặt (Strict Date & Freshness) và kiểm chứng nguồn (Giai đoạn 7):
- CẤM suy đoán ngày phát hành từ tiêu đề, URL, thứ tự kết quả hay lấy ngày truy cập làm published_at.
- Mọi bản ghi chuẩn hóa đều có đủ 12 trường:
  title, source, url, published_at, updated_at, retrieved_at,
  content_type, platform, reliability, relevance, freshness, verification_status
  (+ event_at tùy chọn và display_published_at).
- Nếu thiếu ngày xuất bản xác thực: published_at = None, hiển thị đúng: "không rõ ngày phát hành".
- Phân loại độ tin cậy nguồn theo 6 bậc ưu tiên (chính thức -> báo uy tín -> học thuật -> cộng đồng -> blog phụ).
- Phát hiện nguồn mâu thuẫn & loại bỏ nguồn trùng lặp theo URL chuẩn hóa.
"""

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import re
from typing import Any, Dict, List, Optional, Tuple
import urllib.parse

from modules import system_clock

UNKNOWN_DATE_LABEL = "không rõ ngày phát hành"

# Bậc 1: Website chính thức của tổ chức / doanh nghiệp / nhà phát triển
_OFFICIAL_DOMAINS = (
    "openai.com",
    "anthropic.com",
    "deepmind.google",
    "ai.google.dev",
    "blog.google",
    "developers.cloudflare.com",
    "huggingface.co",
    "deepseek.com",
    "x.ai",
    "groq.com",
    "nvidia.com",
    "developer.nvidia.com",
    "openrouter.ai",
    "microsoft.com",
    "meta.com",
    "ai.meta.com",
    "mistral.ai",
    "qwenlm.github.io",
    "docs.python.org",
    "docs.streamlit.io",
    ".gov.vn",
    ".gov",
    "baochinhphu.vn",
    "thuvienphapluat.vn",
)

# Bậc 2: Tài liệu kỹ thuật, changelog, benchmark công khai chính thức
_OFFICIAL_TECH_DOMAINS = (
    "github.com",
    "lmarena.ai",
    "lmsys.org",
    "artificialanalysis.ai",
    "paperswithcode.com",
    "pypi.org",
    "npmjs.com",
    "readthedocs.io",
)

# Bậc 3: Báo chí & đơn vị xuất bản uy tín
_CREDIBLE_NEWS_DOMAINS = (
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bloomberg.com",
    "techcrunch.com",
    "theverge.com",
    "arstechnica.com",
    "wired.com",
    "vnexpress.net",
    "tuoitre.vn",
    "thanhnien.vn",
    "dantri.com.vn",
    "vietnamnet.vn",
    "laodong.vn",
    "nhandan.vn",
    "qdnd.vn",
    "vtv.vn",
    "vov.vn",
    "cafef.vn",
    "vneconomy.vn",
    "vietstock.vn",
    "tinnhanhchungkhoan.vn",
    "baodautu.vn",
    "bongdaplus.vn",
    "thethao247.vn",
    "espn.com",
    "skysports.com",
    "goal.com",
    "cnbc.com",
    "investing.com",
    "coindesk.com",
)

# Bậc 4: Nghiên cứu khoa học & học thuật
_ACADEMIC_DOMAINS = (
    "arxiv.org",
    "nature.com",
    "science.org",
    "aclweb.org",
    "openreview.net",
    "semanticscholar.org",
    "scholar.google.com",
    "ieee.org",
    "acm.org",
    ".edu",
    ".edu.vn",
)

# Bậc 5: Cộng đồng & mạng xã hội
_SOCIAL_DOMAINS = (
    "youtube.com",
    "youtu.be",
    "tiktok.com",
    "facebook.com",
    "fb.watch",
    "instagram.com",
    "reddit.com",
    "news.ycombinator.com",
    "x.com",
    "twitter.com",
    "threads.net",
)

_NEGATION_CUE_RE = re.compile(
    r"\b(?:không|chưa|ngừng|chấm dứt|không còn|đã hủy|phủ nhận|bác bỏ|not|no longer|denied|false|fake|cancelled)\b",
    re.IGNORECASE,
)


def _domain_of(url: str) -> str:
    try:
        host = urllib.parse.urlsplit(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:
        return ""


def normalize_url_strict(url: str) -> str:
    if not url:
        return ""
    try:
        parsed = urllib.parse.urlsplit(url.strip())
        pairs = [
            (k, v)
            for k, v in urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
            if not k.lower().startswith("utm_") and k.lower() not in ("fbclid", "gclid", "ref", "si")
        ]
        path = parsed.path.rstrip("/") or "/"
        return urllib.parse.urlunsplit((parsed.scheme.lower(), parsed.netloc.lower(), path, urllib.parse.urlencode(pairs), ""))
    except Exception:
        return url.strip().lower().rstrip("/")


def parse_strict_date(raw: Any) -> Optional[str]:
    """
    Chỉ chuẩn hóa chuỗi ngày xuất bản/cập nhật khi có định dạng ngày xác thực rõ ràng.
    Trả về ISO-8601 (UTC hoặc date YYYY-MM-DD) hoặc None nếu không xác minh được.
    TUYỆT ĐỐI KHÔNG tự đoán ngày từ tiêu đề, URL hay thứ tự.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("none", "null", "unknown", "n/a", UNKNOWN_DATE_LABEL):
        return None

    # RFC 2822 (RSS pubDate)
    try:
        dt = parsedate_to_datetime(s)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        pass

    # Epoch timestamp (int/float string >= 1e9)
    if re.fullmatch(r"\d{10}(?:\.\d+)?", s):
        try:
            dt = datetime.fromtimestamp(float(s), tz=timezone.utc)
            if 2000 <= dt.year <= 2100:
                return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            return None

    candidates = [s]
    if len(s) > 25:
        candidates.append(s[:25])
    for cand in candidates:
        for fmt in (
            "%Y-%m-%dT%H:%M:%S%z",
            "%Y-%m-%dT%H:%M:%SZ",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d",
            "%d/%m/%Y",
            "%d-%m-%Y",
            "%Y/%m/%d",
        ):
            try:
                dt = datetime.strptime(cand, fmt)
                if not (2000 <= dt.year <= 2100):
                    continue
                if fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d"):
                    return dt.strftime("%Y-%m-%d")
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except Exception:
                continue
    return None


def classify_reliability(url: str, *, content_type: str = "web") -> Dict[str, Any]:
    """Chấm bậc độ tin cậy nguồn theo thứ tự ưu tiên chính thức (không dựa SEO)."""
    dom = _domain_of(url)
    if not dom:
        return {"tier": 6, "label": "Không rõ nguồn gốc", "score": 0.25}
    if any(dom == d or dom.endswith(d) for d in _OFFICIAL_DOMAINS):
        return {"tier": 1, "label": "Nguồn chính thức", "score": 0.96}
    if any(dom == d or dom.endswith(d) for d in _OFFICIAL_TECH_DOMAINS):
        return {"tier": 2, "label": "Tài liệu/bảng xếp hạng kỹ thuật", "score": 0.9}
    if any(dom == d or dom.endswith(d) for d in _CREDIBLE_NEWS_DOMAINS):
        return {"tier": 3, "label": "Báo chí uy tín", "score": 0.82}
    if any(dom == d or dom.endswith(d) for d in _ACADEMIC_DOMAINS):
        return {"tier": 4, "label": "Nghiên cứu/học thuật", "score": 0.88}
    if content_type in ("video", "social") or any(dom == d or dom.endswith(d) for d in _SOCIAL_DOMAINS):
        return {"tier": 5, "label": "Cộng đồng/mạng xã hội", "score": 0.55}
    if "wikipedia.org" in dom:
        return {"tier": 3, "label": "Bách khoa mở (cần đối chiếu)", "score": 0.72}
    return {"tier": 6, "label": "Blog/nguồn phụ (không dùng làm bằng chứng chính)", "score": 0.42}


def compute_freshness_label(published_at: Optional[str], *, now_dt: Optional[datetime] = None) -> str:
    if not published_at:
        return UNKNOWN_DATE_LABEL
    try:
        ref_now = now_dt or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        if len(published_at) == 10:
            pub = datetime.strptime(published_at, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        else:
            pub = datetime.strptime(published_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        age = ref_now - pub
        hours = age.total_seconds() / 3600.0
        if hours < 24:
            return "Mới (≤24h)"
        days = hours / 24.0
        if days <= 7:
            return f"Trong tuần ({int(days)} ngày)"
        if days <= 30:
            return f"Trong tháng ({int(days)} ngày)"
        if days <= 365:
            return f"Cũ ({int(days // 30)} tháng trước)"
        return f"Rất cũ ({int(days // 365)} năm trước)"
    except Exception:
        return UNKNOWN_DATE_LABEL


def extract_year_from_iso(iso_str: Optional[str]) -> Optional[int]:
    if not iso_str or len(iso_str) < 4:
        return None
    try:
        return int(iso_str[:4])
    except ValueError:
        return None


def _compute_relevance(title: str, snippet: str, query: str) -> float:
    tokens = [t for t in re.findall(r"[\wà-ỹ]+", (query or "").lower()) if len(t) >= 2]
    if not tokens:
        return 0.5
    hay = f"{title} {snippet}".lower()
    hits = sum(1 for t in tokens if t in hay)
    return round(min(1.0, hits / max(1, len(tokens))), 2)


def build_verified_source_record(
    *,
    title: str,
    source: str,
    url: str,
    published_at: Any = None,
    updated_at: Any = None,
    event_at: Any = None,
    retrieved_at: Optional[str] = None,
    content_type: str = "web",  # web | news | video | social | academic | official
    platform: str = "web",
    snippet: str = "",
    query: str = "",
    verified_content: bool = False,
    verified_via_api: bool = False,
    now_dt: Optional[datetime] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Chuẩn hóa mọi nguồn dữ liệu theo đủ 12 trường bắt buộc của Giai đoạn 7."""
    clk = system_clock.get_system_time_snapshot()
    eff_retrieved = retrieved_at or (clk.get("iso") if clk.get("ok") else None)
    norm_pub = parse_strict_date(published_at)
    norm_upd = parse_strict_date(updated_at)
    norm_evt = parse_strict_date(event_at)

    rel_info = classify_reliability(url, content_type=content_type)
    relevance = _compute_relevance(title, snippet, query)
    freshness = compute_freshness_label(norm_pub, now_dt=now_dt)

    if verified_via_api and norm_pub:
        v_status = "verified"
    elif verified_content and norm_pub and rel_info["tier"] <= 4:
        v_status = "verified"
    elif norm_pub and rel_info["tier"] <= 4:
        v_status = "date_verified_partial"
    elif rel_info["tier"] <= 3:
        v_status = "unverified_date"
    else:
        v_status = "unverified"

    dom = _domain_of(url)
    rec: Dict[str, Any] = {
        "title": (title or "Nguồn tham khảo").strip(),
        "source": (source or dom or "unknown").strip(),
        "domain": dom,
        "url": (url or "").strip(),
        "published_at": norm_pub,
        "updated_at": norm_upd,
        "event_at": norm_evt,
        "retrieved_at": eff_retrieved,
        "display_published_at": norm_pub or UNKNOWN_DATE_LABEL,
        "content_type": content_type,
        "platform": platform,
        "reliability": rel_info,
        "relevance": relevance,
        "freshness": freshness,
        "verification_status": v_status,
        "snippet": (snippet or "").strip(),
        "access_mode": "page_read" if verified_content else "search_snippet",
    }
    if extra:
        rec.update(extra)
    return rec


def deduplicate_sources(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    out: List[Dict[str, Any]] = []
    for rec in records:
        u = normalize_url_strict(str(rec.get("url") or ""))
        t = re.sub(r"\s+", " ", str(rec.get("title") or "").strip().lower())
        if u and u in seen_urls:
            continue
        if not u and t and t in seen_titles:
            continue
        if u:
            seen_urls.add(u)
        if t:
            seen_titles.add(t)
        out.append(rec)
    return out


def detect_source_contradictions(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Phát hiện mâu thuẫn đơn giản giữa các nguồn (khác biệt khẳng định/phủ định hoặc nguồn cũ vs mới)."""
    conflicts: List[Dict[str, Any]] = []
    n = len(records)
    for i in range(n):
        a = records[i]
        text_a = f"{a.get('title', '')} {a.get('snippet', '')}"
        toks_a = {t for t in re.findall(r"[\wà-ỹ]{3,}", text_a.lower())}
        neg_a = bool(_NEGATION_CUE_RE.search(text_a))
        yr_a = extract_year_from_iso(a.get("published_at"))

        for j in range(i + 1, n):
            b = records[j]
            text_b = f"{b.get('title', '')} {b.get('snippet', '')}"
            toks_b = {t for t in re.findall(r"[\wà-ỹ]{3,}", text_b.lower())}
            if not toks_a or not toks_b:
                continue
            overlap = len(toks_a & toks_b) / max(1, min(len(toks_a), len(toks_b)))
            if overlap < 0.35:
                continue
            neg_b = bool(_NEGATION_CUE_RE.search(text_b))
            yr_b = extract_year_from_iso(b.get("published_at"))
            if neg_a != neg_b:
                conflicts.append(
                    {
                        "source_a": a.get("title"),
                        "url_a": a.get("url"),
                        "date_a": a.get("display_published_at") or UNKNOWN_DATE_LABEL,
                        "source_b": b.get("title"),
                        "url_b": b.get("url"),
                        "date_b": b.get("display_published_at") or UNKNOWN_DATE_LABEL,
                        "reason": "Hai nguồn cùng chủ đề nhưng có tín hiệu khẳng định/phủ định trái chiều.",
                    }
                )
            elif yr_a and yr_b and abs(yr_a - yr_b) >= 1:
                conflicts.append(
                    {
                        "source_a": a.get("title"),
                        "url_a": a.get("url"),
                        "date_a": str(a.get("published_at")),
                        "source_b": b.get("title"),
                        "url_b": b.get("url"),
                        "date_b": str(b.get("published_at")),
                        "reason": f"Chênh lệch thời gian giữa hai nguồn ({yr_a} vs {yr_b}); cần tách bạch giai đoạn khi tổng hợp.",
                    }
                )
    return conflicts[:6]


def partition_sources_by_era(
    records: List[Dict[str, Any]],
    *,
    historical_year: int,
    current_year: int,
) -> Dict[str, List[Dict[str, Any]]]:
    """Tách riêng nguồn theo giai đoạn năm (vd: 2024 vs hiện tại) để cấm trộn dữ liệu cũ với mới."""
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "historical": [],
        "current": [],
        "undated_or_other": [],
    }
    for r in records:
        yr = extract_year_from_iso(r.get("published_at"))
        if yr == historical_year:
            buckets["historical"].append(r)
        elif yr is not None and yr >= current_year:
            buckets["current"].append(r)
        else:
            buckets["undated_or_other"].append(r)
    return buckets
