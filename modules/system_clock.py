from __future__ import annotations

"""
modules/system_clock.py
Đồng hồ hệ thống thực (System Clock) độc lập với Web Search cho VTUS AI (Giai đoạn 7):
- Múi giờ mặc định: Asia/Ho_Chi_Minh (fallback UTC+07:00 nếu Windows thiếu tzdata).
- Tự xác định ngày, tháng, năm, thứ, giờ, phút, hôm nay, hôm qua, ngày mai, tuần này, tháng này.
- KHÔNG hardcode ngày hiện tại trong system prompt và KHÔNG gọi Web Search cho câu hỏi ngày giờ.
- Phân biệt rõ thời gian hệ thống (system time) với published_at, updated_at, event_at, retrieved_at.
"""

from datetime import date, datetime, timedelta, timezone
import re
from typing import Any, Callable, Dict, Optional

try:
    from zoneinfo import ZoneInfo

    _DEFAULT_TZ = ZoneInfo("Asia/Ho_Chi_Minh")
except Exception:
    _DEFAULT_TZ = timezone(timedelta(hours=7), name="Asia/Ho_Chi_Minh")

DEFAULT_TIMEZONE_NAME = "Asia/Ho_Chi_Minh"

_WEEKDAYS_VI = (
    "Thứ Hai",
    "Thứ Ba",
    "Thứ Tư",
    "Thứ Năm",
    "Thứ Sáu",
    "Thứ Bảy",
    "Chủ Nhật",
)

_CLOCK_ONLY_RE = re.compile(
    r"(?i)^\s*(?:cho\s+(?:tôi|mình)\s+hỏi\s+)?"
    r"(?:"
    r"hôm\s+nay\s+(?:là\s+)?(?:ngày|thứ)(?:\s+(?:mấy|bao\s+nhiêu|gì))?"
    r"|ngày\s+hôm\s+nay(?:\s+là\s+(?:ngày|thứ)?\s*(?:mấy|bao\s+nhiêu))?"
    r"|hôm\s+qua\s+là\s+(?:ngày|thứ)\s*(?:mấy|bao\s+nhiêu)"
    r"|ngày\s+mai\s+là\s+(?:ngày|thứ)\s*(?:mấy|bao\s+nhiêu)"
    r"|bây\s+giờ\s+là\s+mấy\s+giờ"
    r"|mấy\s+giờ\s+rồi"
    r"|thứ\s+mấy\s+(?:rồi|hôm\s+nay)"
    r"|năm\s+nay\s+là\s+năm\s+(?:mấy|bao\s+nhiêu)"
    r"|tháng\s+này\s+là\s+tháng\s+(?:mấy|bao\s+nhiêu)"
    r"|what\s+(?:date|day|time)\s+is\s+it(?:\s+today)?"
    r"|what\s+is\s+today'?s\s+date"
    r")\s*[?!.]*\s*$"
)

_NEWS_OR_EXTERNAL_RE = re.compile(
    r"(?i)\b(?:tin\s*tức|news|sự\s*kiện|giá|thời\s*tiết|tỷ\s*giá|lịch\s*thi\s*đấu|chứng\s*khoán"
    r"|ra\s*mắt|phát\s*hành|mới\s*nhất|cập\s*nhật|diễn\s*ra|trending|xu\s*hướng|video|tiktok|youtube)\b"
)


def _load_tz(tz_name: str = DEFAULT_TIMEZONE_NAME):
    if tz_name == DEFAULT_TIMEZONE_NAME:
        return _DEFAULT_TZ
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo(tz_name)
    except Exception:
        return _DEFAULT_TZ


def get_system_time_snapshot(
    *,
    tz_name: str = DEFAULT_TIMEZONE_NAME,
    clock_fn: Optional[Callable[[], datetime]] = None,
) -> Dict[str, Any]:
    """Đọc thời gian thực từ đồng hồ hệ thống; không tự đoán nếu đồng hồ lỗi."""
    try:
        tz = _load_tz(tz_name)
        now = clock_fn() if callable(clock_fn) else datetime.now(tz)
        if now.tzinfo is None:
            now = now.replace(tzinfo=tz)
        else:
            now = now.astimezone(tz)

        today_d: date = now.date()
        yesterday_d = today_d - timedelta(days=1)
        tomorrow_d = today_d + timedelta(days=1)
        week_start = today_d - timedelta(days=today_d.weekday())
        week_end = week_start + timedelta(days=6)
        weekday_vi = _WEEKDAYS_VI[today_d.weekday()]

        return {
            "ok": True,
            "timezone": tz_name,
            "iso": now.isoformat(timespec="seconds"),
            "utc_iso": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
            "date_vi": now.strftime("%d/%m/%Y"),
            "time_vi": now.strftime("%H:%M"),
            "weekday_vi": weekday_vi,
            "year": now.year,
            "month": now.month,
            "day": now.day,
            "hour": now.hour,
            "minute": now.minute,
            "yesterday_vi": yesterday_d.strftime("%d/%m/%Y"),
            "tomorrow_vi": tomorrow_d.strftime("%d/%m/%Y"),
            "week_range_vi": f"{week_start.strftime('%d/%m/%Y')} – {week_end.strftime('%d/%m/%Y')}",
            "month_label_vi": now.strftime("%m/%Y"),
            "display_full": f"{weekday_vi}, ngày {now.strftime('%d/%m/%Y')}, {now.strftime('%H:%M')} ({tz_name})",
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "timezone": tz_name,
            "iso": None,
            "utc_iso": None,
            "date_vi": None,
            "time_vi": None,
            "weekday_vi": None,
            "year": None,
            "error": f"Không thể đọc đồng hồ hệ thống: {exc}",
        }


def is_clock_only_query(query: str) -> bool:
    """True nếu câu hỏi chỉ hỏi ngày/giờ hiện tại (xử lý bằng System Clock, KHÔNG gọi Web Search)."""
    q = (query or "").strip()
    if not q or len(q) > 120:
        return False
    if _NEWS_OR_EXTERNAL_RE.search(q):
        return False
    return bool(_CLOCK_ONLY_RE.match(q))


def answer_clock_query(
    query: str,
    *,
    tz_name: str = DEFAULT_TIMEZONE_NAME,
    clock_fn: Optional[Callable[[], datetime]] = None,
) -> Dict[str, Any]:
    """Sinh câu trả lời ngắn gọn, chính xác từ đồng hồ hệ thống."""
    snap = get_system_time_snapshot(tz_name=tz_name, clock_fn=clock_fn)
    if not snap.get("ok"):
        return {
            "ok": False,
            "snapshot": snap,
            "answer": "Hiện tôi không thể xác định ngày giờ từ đồng hồ hệ thống nên không thể đoán.",
        }

    q = (query or "").lower()
    if "hôm qua" in q:
        ans = f"Hôm qua là ngày **{snap['yesterday_vi']}** (theo giờ `{snap['timezone']}`)."
    elif "ngày mai" in q:
        ans = f"Ngày mai là ngày **{snap['tomorrow_vi']}** (theo giờ `{snap['timezone']}`)."
    elif "mấy giờ" in q or "what time" in q:
        ans = f"Bây giờ là **{snap['time_vi']}** — {snap['weekday_vi']}, ngày **{snap['date_vi']}** (`{snap['timezone']}`)."
    elif "năm nay" in q:
        ans = f"Năm hiện tại theo đồng hồ hệ thống là **{snap['year']}**."
    elif "tháng này" in q:
        ans = f"Tháng hiện tại theo đồng hồ hệ thống là **tháng {snap['month']}/{snap['year']}**."
    else:
        ans = f"Hôm nay là **{snap['weekday_vi']}, ngày {snap['date_vi']}** (hiện tại {snap['time_vi']}, múi giờ `{snap['timezone']}`)."

    return {"ok": True, "snapshot": snap, "answer": ans}


def format_clock_context(
    *,
    tz_name: str = DEFAULT_TIMEZONE_NAME,
    clock_fn: Optional[Callable[[], datetime]] = None,
) -> str:
    """Tạo khối ngữ cảnh đồng hồ hệ thống (không hardcode ngày) để nạp vào System Instruction."""
    snap = get_system_time_snapshot(tz_name=tz_name, clock_fn=clock_fn)
    if not snap.get("ok"):
        return "[SYSTEM CLOCK]: Không thể xác định thời gian hiện tại từ đồng hồ hệ thống. Không được tự đoán ngày giờ."
    return (
        f"[SYSTEM CLOCK — {snap['timezone']}]\n"
        f"- Thời gian hiện tại: {snap['display_full']}\n"
        f"- Hôm qua: {snap['yesterday_vi']} | Hôm nay: {snap['date_vi']} | Ngày mai: {snap['tomorrow_vi']}\n"
        f"- Tuần này: {snap['week_range_vi']} | Tháng này: {snap['month_label_vi']}\n"
        "- Lưu ý: Luôn phân biệt thời gian hệ thống ở trên với ngày xuất bản (published_at), ngày cập nhật (updated_at), "
        "ngày sự kiện (event_at) và thời điểm thu thập (retrieved_at) của từng nguồn."
    )
