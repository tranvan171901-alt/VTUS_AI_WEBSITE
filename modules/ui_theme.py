from __future__ import annotations

"""
modules/ui_theme.py
Bộ giao diện Futuristic Dark / Light-safe cho VTUS AI (Giai đoạn 6):
- Bảng màu công nghệ (#080D18, #101827, #17243A, #00D9FF, #2563EB, #8B5CF6, #FF4545, #EAF2FF)
- Đèn LED vuông pixel biểu thị trạng thái thực thi (màu + nhãn chữ + chuyển động êm)
- Hai nhân vật AI nguyên bản xuất dạng PNG data-URI (tương thích 100% DOMPurify của st.html):
  * `iron_core`: Aegis Core (lõi giáp năng lượng & HUD tương lai)
  * `vtus_bot`: VTUS-01 (robot pixel thương hiệu VTUS AI)
  * `minimal`: Lõi LED vuông tối giản
- Hỗ trợ tắt hiệu ứng / giảm chuyển động và tối ưu responsive cho máy tính, tablet, điện thoại.
"""

import base64
from functools import lru_cache
import html
import io
from pathlib import Path
from typing import Dict, List, Tuple

try:
    from PIL import Image, ImageDraw, ImageFilter

    HAS_PIL = True
except Exception:
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]
    ImageFilter = None  # type: ignore[assignment]
    HAS_PIL = False

WALLPAPERS_DIR = Path(__file__).resolve().parent.parent / "assets" / "wallpapers"

WALLPAPER_CATALOG: List[Dict[str, str]] = [
    {"id": "exo_helmet", "file": "vtus_exo_helmet.jpg", "label": "Giáp năng lượng HUD"},
    {"id": "robot_cyan", "file": "vtus_robot_cyan.jpg", "label": "Robot VTUS-01"},
    {"id": "sentinel_bridge", "file": "vtus_sentinel_bridge.jpg", "label": "Cầu chỉ huy Sentinel"},
]

WALLPAPER_PRESETS: Dict[str, str] = {
    "all": "Tự động luân phiên (Giáp & Robot)",
    "exo_helmet": "Chỉ Giáp năng lượng HUD",
    "robot_cyan": "Chỉ Robot VTUS-01",
    "sentinel_bridge": "Chỉ Cầu chỉ huy Sentinel",
}

MASCOT_OPTIONS: Dict[str, str] = {
    "iron_core": "Aegis Core (Giáp năng lượng)",
    "vtus_bot": "VTUS-01 (Robot AI)",
    "minimal": "Tối giản (Chỉ LED vuông)",
}

STATE_META: Dict[str, Dict[str, str]] = {
    "idle": {"label": "Sẵn sàng", "color": "#00D9FF", "glow": "rgba(0,217,255,0.42)", "cls": "vtus-st-idle"},
    "thinking": {"label": "Đang suy luận", "color": "#8B5CF6", "glow": "rgba(139,92,246,0.5)", "cls": "vtus-st-thinking"},
    "searching": {"label": "Đang tra cứu Web", "color": "#00D9FF", "glow": "rgba(0,217,255,0.55)", "cls": "vtus-st-searching"},
    "processing": {"label": "Đang xử lý tác vụ", "color": "#2563EB", "glow": "rgba(37,99,235,0.5)", "cls": "vtus-st-processing"},
    "done": {"label": "Hoàn tất", "color": "#22C55E", "glow": "rgba(34,197,94,0.45)", "cls": "vtus-st-done"},
    "error": {"label": "Cảnh báo lỗi", "color": "#FF4545", "glow": "rgba(255,69,69,0.55)", "cls": "vtus-st-error"},
}


def _hex_rgba(hex_color: str, alpha: int = 255) -> Tuple[int, int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0, 217, 255, alpha)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha)


@lru_cache(maxsize=64)
def _render_mascot_png_bytes(mascot_id: str, accent_hex: str, theme_type: str = "dark") -> bytes:
    """
    Vẽ nhân vật AI nguyên bản độ phân giải cao (144x144 RGBA) bằng Pillow + hiệu ứng glow.
    Hỗ trợ hai bảng nền Dark/Light để dùng cả cho banner `st.html()` (data-URI) lẫn
    avatar mặc định trong `st.chat_message("assistant", avatar=...)`.
    """
    if not HAS_PIL or Image is None or ImageDraw is None or ImageFilter is None:
        return b""

    is_light = str(theme_type or "dark").lower() == "light"
    size = 144
    accent = _hex_rgba(accent_hex, 255)
    accent_soft = _hex_rgba(accent_hex, 130)
    accent_core = (255, 255, 255, 255) if is_light else (234, 248, 255, 255)
    navy_dark = (15, 23, 42, 255) if is_light else (8, 13, 24, 255)
    armor_base = (240, 247, 255, 255) if is_light else (16, 24, 39, 255)
    armor_mid = (219, 234, 254, 255) if is_light else (25, 39, 64, 255)
    steel_line = (100, 116, 139, 255) if is_light else (49, 77, 118, 255)
    purple = (124, 58, 237, 255) if is_light else (139, 92, 246, 255)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow_layer = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow_layer)
    d = ImageDraw.Draw(canvas)

    if mascot_id == "vtus_bot":
        # Hào quang nền phía sau robot
        gd.rounded_rectangle([24, 30, 120, 108], radius=16, fill=_hex_rgba(accent_hex, 70 if is_light else 95))
        gd.ellipse([58, 4, 86, 32], fill=_hex_rgba(accent_hex, 95 if is_light else 140))

        # Ăng-ten kép LED vuông
        d.rectangle([68, 16, 76, 32], fill=steel_line)
        d.rounded_rectangle([63, 7, 81, 20], radius=3, fill=accent)
        d.rectangle([40, 26, 46, 34], fill=steel_line)
        d.rectangle([38, 20, 48, 28], fill=purple)
        d.rectangle([98, 26, 104, 34], fill=steel_line)
        d.rectangle([96, 20, 106, 28], fill=purple)

        # Tai bên & đầu robot VTUS-01
        d.rounded_rectangle([14, 54, 28, 86], radius=4, fill=armor_mid, outline=accent_soft, width=2)
        d.rounded_rectangle([116, 54, 130, 86], radius=4, fill=armor_mid, outline=accent_soft, width=2)
        d.rounded_rectangle([24, 30, 120, 104], radius=14, fill=armor_base, outline=accent, width=4)
        # Viền sáng trên trán
        d.rounded_rectangle([38, 37, 106, 43], radius=2, fill=steel_line)

        # Màn hình kính visor
        d.rounded_rectangle([36, 48, 108, 86], radius=8, fill=navy_dark, outline=steel_line, width=2)
        # Đôi mắt LED vuông phát sáng
        gd.rounded_rectangle([46, 57, 65, 76], radius=4, fill=accent)
        gd.rounded_rectangle([79, 57, 98, 76], radius=4, fill=accent)
        d.rounded_rectangle([48, 59, 63, 74], radius=3, fill=accent)
        d.rounded_rectangle([81, 59, 96, 74], radius=3, fill=accent)
        d.rectangle([52, 62, 59, 69], fill=accent_core)
        d.rectangle([85, 62, 92, 69], fill=accent_core)

        # Cổ & thân chứa ma trận LED 3 ô
        d.rectangle([58, 104, 86, 113], fill=steel_line)
        d.rounded_rectangle([36, 111, 108, 138], radius=8, fill=armor_mid, outline=accent, width=3)
        d.rectangle([50, 120, 62, 130], fill=accent)
        d.rectangle([66, 120, 78, 130], fill=purple)
        d.rectangle([82, 120, 94, 130], fill=accent)

    elif mascot_id == "minimal":
        gd.rounded_rectangle([22, 22, 122, 122], radius=14, fill=_hex_rgba(accent_hex, 85 if is_light else 120))
        d.rounded_rectangle([20, 20, 124, 124], radius=12, fill=armor_base, outline=accent, width=5)
        d.rounded_rectangle([36, 36, 108, 108], radius=8, fill=navy_dark, outline=steel_line, width=2)
        gd.rounded_rectangle([48, 48, 96, 96], radius=6, fill=accent)
        d.rounded_rectangle([50, 50, 94, 94], radius=5, fill=accent)
        d.rounded_rectangle([60, 60, 84, 84], radius=3, fill=accent_core)

    else:
        # Default: iron_core — Aegis Core (nguyên bản giáp năng lượng & lõi HUD)
        outer_hex = [(72, 8), (124, 34), (132, 90), (72, 136), (12, 90), (20, 34)]
        inner_plate = [(72, 20), (112, 41), (118, 84), (72, 122), (26, 84), (32, 41)]
        cheek_left = [(24, 62), (50, 74), (48, 98), (22, 84)]
        cheek_right = [(120, 62), (94, 74), (96, 98), (122, 84)]

        # Hào quang nền lõi năng lượng & khung ngoài
        gd.polygon(outer_hex, fill=_hex_rgba(accent_hex, 60 if is_light else 85))
        gd.ellipse([44, 66, 100, 118], fill=_hex_rgba(accent_hex, 120 if is_light else 165))

        # Khung giáp chính
        d.polygon(outer_hex, fill=armor_base, outline=accent, width=4)
        d.polygon(inner_plate, fill=armor_mid, outline=steel_line, width=2)
        # Má giáp & đường HUD đối xứng
        d.polygon(cheek_left, fill=navy_dark, outline=steel_line, width=2)
        d.polygon(cheek_right, fill=navy_dark, outline=steel_line, width=2)
        d.line([(72, 22), (72, 54)], fill=accent_soft, width=3)
        d.line([(36, 42), (58, 52)], fill=purple, width=3)
        d.line([(108, 42), (86, 52)], fill=purple, width=3)

        # Khe visor năng lượng phát sáng
        visor_l = [(36, 54), (63, 59), (60, 67), (35, 62)]
        visor_r = [(108, 54), (81, 59), (84, 67), (109, 62)]
        gd.polygon(visor_l, fill=accent)
        gd.polygon(visor_r, fill=accent)
        d.polygon(visor_l, fill=accent)
        d.polygon(visor_r, fill=accent)
        d.line([(41, 59), (58, 62)], fill=accent_core, width=2)
        d.line([(103, 59), (86, 62)], fill=accent_core, width=2)

        # Lõi năng lượng hình thoi/tam giác trung tâm
        d.ellipse([48, 74, 96, 118], fill=navy_dark, outline=accent, width=4)
        core_outer = [(72, 79), (90, 90), (72, 113), (54, 90)]
        core_inner = [(72, 85), (82, 91), (72, 105), (62, 91)]
        d.polygon(core_outer, fill=accent_soft, outline=accent, width=2)
        d.polygon(core_inner, fill=accent_core)

        # Dấu góc HUD kiểu pixel vuông
        for cx, cy in ((12, 12), (126, 12), (12, 126), (126, 126)):
            d.rectangle([cx, cy, cx + 6, cy + 6], fill=accent)

    glow_blurred = glow_layer.filter(ImageFilter.GaussianBlur(radius=7 if is_light else 9))
    merged = Image.alpha_composite(glow_blurred, canvas)
    buf = io.BytesIO()
    merged.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


@lru_cache(maxsize=32)
def _render_mascot_png_data_uri(mascot_id: str, accent_hex: str, theme_type: str = "dark") -> str:
    raw = _render_mascot_png_bytes(mascot_id, accent_hex, theme_type)
    if not raw:
        return ""
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def get_chat_avatar_png_bytes(
    mascot_id: str = "iron_core",
    theme_type: str = "dark",
    accent_hex: str | None = None,
) -> bytes:
    """
    Trả về ảnh avatar PNG bytes cho `st.chat_message("assistant", avatar=...)`.
    Tự động đổi màu nhấn và nền theo giao diện Dark/Light và nhân vật VTUS AI đang chọn.
    """
    t = "light" if str(theme_type or "dark").lower() == "light" else "dark"
    m_id = mascot_id if mascot_id in MASCOT_OPTIONS else "iron_core"
    eff_accent = accent_hex or ("#0284C7" if t == "light" else "#00D9FF")
    return _render_mascot_png_bytes(m_id, eff_accent, t)


def _mascot_img_tag(mascot_id: str, accent_hex: str, size: int = 48, alt: str = "VTUS AI") -> str:
    uri = _render_mascot_png_data_uri(mascot_id, accent_hex)
    safe_alt = html.escape(alt)
    if uri:
        return (
            f'<img class="vtus-mascot-img" src="{uri}" width="{size}" height="{size}" '
            f'alt="{safe_alt}" style="width:{size}px;height:{size}px;flex-shrink:0;display:block;object-fit:contain;" />'
        )
    # Fallback CSS pixel badge nếu môi trường thiếu Pillow
    return (
        f'<span class="vtus-mascot-fallback" aria-hidden="true" '
        f'style="display:inline-block;width:{max(20, size // 2)}px;height:{max(20, size // 2)}px;'
        f'background:{accent_hex};border-radius:3px;box-shadow:0 0 10px {accent_hex};"></span>'
    )


@lru_cache(maxsize=12)
def _load_wallpaper_data_uri(filename: str) -> str:
    """Nạp ảnh nền 16:9 từ assets/wallpapers thành data-URI base64 (cache trong RAM)."""
    path = (WALLPAPERS_DIR / filename).resolve()
    if path.parent != WALLPAPERS_DIR.resolve() or not path.is_file():
        return ""
    try:
        raw = path.read_bytes()
        b64 = base64.b64encode(raw).decode("ascii")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{b64}"
    except Exception:
        return ""


def get_available_wallpapers() -> List[Dict[str, str]]:
    """Liệt kê các hình nền thực sự tồn tại trong assets/wallpapers (tự nhận cả ảnh mới thêm vào)."""
    out: List[Dict[str, str]] = []
    seen_files: set[str] = set()
    for w in WALLPAPER_CATALOG:
        if (WALLPAPERS_DIR / w["file"]).is_file():
            out.append(w)
            seen_files.add(w["file"].lower())
    if WALLPAPERS_DIR.is_dir():
        for fp in sorted(WALLPAPERS_DIR.iterdir()):
            if not fp.is_file() or fp.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            if fp.name.lower() in seen_files:
                continue
            stem_lbl = fp.stem.replace("_", " ").replace("-", " ").strip().title()
            out.append({"id": fp.stem.lower(), "file": fp.name, "label": stem_lbl or fp.name})
            seen_files.add(fp.name.lower())
    return out


def render_dynamic_wallpaper_html(
    *,
    enabled: bool = True,
    preset: str = "all",
    theme_type: str = "dark",
    interval_s: int = 14,
    overlay_opacity: float = 0.56,
    reduced_motion: bool = False,
    start_offset: int = 0,
) -> str:
    """
    Sinh lớp hình nền động toàn màn hình (pure CSS crossfade, KHÔNG cần JS)
    tương thích hoàn toàn với Dark Mode & Light Mode:
    - Tự động chuyển cảnh mượt giữa giáp năng lượng công nghệ & robot VTUS AI.
    - Negative animation-delay giúp khung hình đầu hiển thị ngay lập tức, không nháy đen.
    - Khi tắt hiệu ứng/bật Giảm chuyển động vẫn giữ nền tĩnh sắc nét.
    """
    if not enabled:
        return ""

    items = get_available_wallpapers()
    if not items:
        return ""

    if preset != "all":
        filtered = [w for w in items if w["id"] == preset]
        if filtered:
            items = filtered

    # Xoay vòng bắt đầu theo start_offset để nút "Đổi nền kế tiếp" đổi ảnh ngay lập tức
    if len(items) > 1 and start_offset:
        off = int(start_offset) % len(items)
        items = items[off:] + items[:off]

    slides: List[Tuple[str, str]] = []
    for it in items:
        uri = _load_wallpaper_data_uri(it["file"])
        if uri:
            slides.append((it["id"], uri))
    if not slides:
        return ""

    is_light = str(theme_type or "dark").lower() == "light"
    alpha = max(0.28, min(0.92, float(overlay_opacity)))
    if is_light:
        # Chế độ sáng: phủ lớp kính sương trắng-xanh nhẹ để chữ tối đọc cực rõ
        scrim_bg = (
            f"linear-gradient(135deg, rgba(247,250,255,{min(0.94, alpha + 0.16):.2f}), "
            f"rgba(232,243,255,{min(0.90, alpha + 0.08):.2f}) 55%, "
            f"rgba(241,245,249,{min(0.92, alpha + 0.12):.2f}))"
        )
        base_bg = "#F7FAFF"
        img_filter = "brightness(1.12) contrast(0.92) saturate(0.82)"
    else:
        # Chế độ tối: phủ lớp gradient navy sâu để giữ trọn độ ngầu & tương phản cyan
        scrim_bg = (
            f"linear-gradient(125deg, rgba(8,13,24,{min(0.92, alpha + 0.18):.2f}) 0%, "
            f"rgba(8,13,24,{alpha:.2f}) 58%, "
            f"rgba(10,18,34,{max(0.22, alpha - 0.16):.2f}) 100%)"
        )
        base_bg = "#080D18"
        img_filter = "brightness(0.92) contrast(1.06) saturate(1.06)"

    n = len(slides)
    step_s = max(6, min(60, int(interval_s)))
    total_s = n * step_s
    kf_name = f"vtusWpCycle_{n}_{step_s}"

    if n > 1 and not reduced_motion:
        fade_in = round(min(6.0, 100.0 / (n * 4.5)), 2)
        hold_end = round(100.0 / n, 2)
        fade_out = round(min(99.5, hold_end + fade_in), 2)
        kf_css = f"""
        @keyframes {kf_name} {{
            0% {{ opacity: 0; transform: scale(1.0); }}
            {fade_in}% {{ opacity: 1; transform: scale(1.015); }}
            {hold_end}% {{ opacity: 1; transform: scale(1.035); }}
            {fade_out}% {{ opacity: 0; transform: scale(1.045); }}
            100% {{ opacity: 0; transform: scale(1.0); }}
        }}
        """
        slide_divs = "".join(
            f'<div class="vtus-wp-slide" style="background-image:url(\'{uri}\');'
            f'animation:{kf_name} {total_s}s ease-in-out -{idx * step_s}s infinite;'
            f'filter:{img_filter};"></div>'
            for idx, (_, uri) in enumerate(slides)
        )
    else:
        kf_css = ""
        uri0 = slides[0][1]
        slide_divs = (
            f'<div class="vtus-wp-slide" style="background-image:url(\'{uri0}\');'
            f'opacity:1;filter:{img_filter};"></div>'
        )

    return f"""
    <style>
    {kf_css}
    .vtus-wp-stage {{
        position: fixed;
        inset: 0;
        width: 100vw;
        height: 100dvh;
        overflow: hidden;
        pointer-events: none;
        z-index: 0;
        background-color: {base_bg};
    }}
    .vtus-wp-slide {{
        position: absolute;
        inset: -2%;
        width: 104%;
        height: 104%;
        background-size: cover;
        background-position: right center;
        background-repeat: no-repeat;
        opacity: 0;
        will-change: opacity, transform;
    }}
    .vtus-wp-scrim {{
        position: absolute;
        inset: 0;
        background: {scrim_bg};
    }}
    /* Giữ nền động phía dưới mà không phá vỡ stacking context / thanh cuộn sidebar */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stHeader"] {{
        background: transparent !important;
    }}
    [data-testid="stMain"] {{
        position: relative;
        z-index: 1;
    }}
    [data-testid="stSidebar"] {{
        position: relative;
        z-index: 2;
        height: 100dvh !important;
        max-height: 100dvh !important;
        display: flex !important;
        flex-direction: column !important;
        overflow: hidden !important;
        background: {"rgba(248, 251, 255, 0.90)" if is_light else "rgba(10, 16, 30, 0.88)"} !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid {"rgba(148,163,184,0.35)" if is_light else "rgba(0,217,255,0.16)"};
    }}
    [data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebarContent"] {{
        flex: 1 1 auto !important;
        min-height: 0 !important;
        height: 100% !important;
        max-height: 100dvh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        -webkit-overflow-scrolling: touch !important;
        overscroll-behavior: contain;
        scrollbar-width: thin;
        scrollbar-color: {"rgba(2,132,199,0.45)" if is_light else "rgba(0,217,255,0.45)"} transparent;
    }}
    [data-testid="stSidebarContent"]::-webkit-scrollbar,
    [data-testid="stSidebar"] > div:first-child::-webkit-scrollbar {{
        width: 6px;
    }}
    [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb,
    [data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb {{
        background: {"rgba(2,132,199,0.45)" if is_light else "rgba(0,217,255,0.42)"};
        border-radius: 999px;
    }}
    [data-testid="stSidebarUserContent"] {{
        overflow: visible !important;
        padding-bottom: 3rem !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
    }}
    [data-testid="stSidebarUserContent"] > *,
    [data-testid="stSidebarUserContent"] .stButton,
    [data-testid="stSidebarUserContent"] .stButton > button,
    [data-testid="stSidebarUserContent"] .stSelectbox,
    [data-testid="stSidebarUserContent"] .stExpander {{
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
    }}
    [data-testid="stSidebarUserContent"] [data-baseweb="button-group"],
    [data-testid="stSidebarUserContent"] [role="radiogroup"] {{
        flex-wrap: wrap !important;
        max-width: 100% !important;
    }}
    [data-testid="stSidebarUserContent"] .stButton > button {{
        overflow: hidden;
        text-overflow: ellipsis;
    }}
    [data-testid="stMain"] .stColumn {{
        min-width: 0 !important;
    }}
    [data-testid="stBottom"] {{
        position: relative;
        z-index: 1;
        background: linear-gradient(to top, {"rgba(247,250,255,0.92)" if is_light else "rgba(8,13,24,0.92)"}, transparent) !important;
    }}
    .stChatMessage {{
        background: {"rgba(255, 255, 255, 0.88)" if is_light else "rgba(12, 20, 36, 0.78)"} !important;
        border-color: {"rgba(2,132,199,0.22)" if is_light else "rgba(0,217,255,0.20)"} !important;
        backdrop-filter: blur(10px);
    }}
    @media (max-width: 768px) {{
        .vtus-wp-slide {{
            background-position: 72% center;
        }}
    }}
    @media (prefers-reduced-motion: reduce) {{
        .vtus-wp-slide {{
            animation: none !important;
        }}
        .vtus-wp-slide:first-child {{
            opacity: 1 !important;
        }}
    }}
    </style>
    <div class="vtus-wp-stage" aria-hidden="true">
        {slide_divs}
        <div class="vtus-wp-scrim"></div>
    </div>
    """


def build_futuristic_css(*, effects_enabled: bool = True, reduced_motion: bool = False) -> str:
    """Sinh CSS Futuristic Dark nhẹ, tối ưu hiệu năng và hỗ trợ chế độ giảm chuyển động."""
    anim_css = ""
    if effects_enabled and not reduced_motion:
        anim_css = """
        @keyframes vtusLedPulse {
            0%, 100% { opacity: 0.48; transform: scale(0.94); }
            50% { opacity: 1; transform: scale(1.08); }
        }
        @keyframes vtusLedChase {
            0%, 100% { opacity: 0.25; box-shadow: none; }
            35% { opacity: 1; box-shadow: 0 0 9px var(--vtus-accent); }
        }
        @keyframes vtusCoreFloat {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-3px); }
        }
        .vtus-anim .vtus-led-sq {
            animation: vtusLedChase 1.9s ease-in-out infinite;
        }
        .vtus-anim .vtus-led-sq:nth-child(2) { animation-delay: 0.16s; }
        .vtus-anim .vtus-led-sq:nth-child(3) { animation-delay: 0.32s; }
        .vtus-anim .vtus-led-sq:nth-child(4) { animation-delay: 0.48s; }
        .vtus-anim .vtus-led-sq:nth-child(5) { animation-delay: 0.64s; }
        .vtus-anim.vtus-st-idle .vtus-led-sq {
            animation: vtusLedPulse 3.2s ease-in-out infinite;
        }
        .vtus-anim.vtus-st-done .vtus-led-sq {
            animation: none;
            opacity: 1;
            box-shadow: 0 0 6px rgba(34,197,94,0.5);
        }
        .vtus-anim.vtus-st-error .vtus-led-sq {
            animation: vtusLedPulse 1.6s ease-in-out infinite;
        }
        .vtus-anim .vtus-mascot-img {
            animation: vtusCoreFloat 4s ease-in-out infinite;
        }
        """

    if effects_enabled:
        glow_css = """
        .vtus-hero-card {
            box-shadow:
                0 0 0 1px rgba(0,217,255,0.28),
                0 0 28px rgba(0,217,255,0.08),
                0 14px 36px rgba(4,8,16,0.5),
                inset 0 1px 0 rgba(255,255,255,0.07);
            backdrop-filter: blur(10px);
        }
        .stChatMessage {
            border: 1px solid rgba(0,217,255,0.16);
            border-radius: 10px;
            background: rgba(16,24,39,0.52);
            padding: 0.7rem 0.95rem;
            margin-bottom: 0.6rem;
        }
        .vtus-led-bar .vtus-led-sq {
            box-shadow: 0 0 7px var(--vtus-glow);
        }
        """
    else:
        glow_css = """
        .stChatMessage {
            border: 1px solid rgba(143,166,196,0.22);
            border-radius: 10px;
            padding: 0.6rem 0.85rem;
            margin-bottom: 0.5rem;
        }
        """

    return f"""
    <style>
    :root {{
        --vtus-cyan: #00D9FF;
        --vtus-blue: #2563EB;
        --vtus-purple: #8B5CF6;
        --vtus-red: #FF4545;
        --vtus-green: #22C55E;
        --vtus-accent: #00D9FF;
        --vtus-glow: rgba(0,217,255,0.42);
    }}

    /* Tương thích khi chuyển Light Mode trong Settings */
    [data-theme="light"] .stChatMessage,
    .stApp[data-theme="light"] .stChatMessage {{
        background: rgba(255,255,255,0.9) !important;
        border-color: #CBD5E1 !important;
    }}
    [data-theme="light"] .vtus-hero-card,
    .stApp[data-theme="light"] .vtus-hero-card {{
        background:
            radial-gradient(circle at 7% 50%, rgba(2,132,199,0.14), transparent 38%),
            linear-gradient(135deg, rgba(255,255,255,0.92), rgba(240,247,255,0.90)) !important;
        color: #0F172A !important;
        border-color: rgba(2,132,199,0.34) !important;
    }}
    [data-theme="light"] .vtus-hero-title,
    .stApp[data-theme="light"] .vtus-hero-title {{
        color: #0F172A !important;
    }}
    [data-theme="light"] .vtus-hero-sub,
    .stApp[data-theme="light"] .vtus-hero-sub {{
        color: #334155 !important;
    }}
    [data-theme="light"] .vtus-status-strip,
    .stApp[data-theme="light"] .vtus-status-strip {{
        background: rgba(255,255,255,0.92) !important;
        color: #0F172A !important;
        border-color: rgba(2,132,199,0.30) !important;
    }}

    /* Khung Command Hero có lưới micro-grid + góc HUD công nghệ */
    .vtus-hero-card {{
        position: relative;
        display: flex;
        align-items: center;
        gap: 1.15rem;
        padding: 1.1rem 1.3rem;
        border-radius: 12px;
        border: 1px solid rgba(0,217,255,0.34);
        background:
            radial-gradient(circle at 7% 50%, rgba(0,217,255,0.16), transparent 36%),
            radial-gradient(circle at 92% 18%, rgba(139,92,246,0.14), transparent 34%),
            linear-gradient(135deg, rgba(16,24,39,0.96), rgba(23,36,58,0.88));
        color: #EAF2FF;
        margin: 0.25rem 0 0.9rem 0;
        overflow: hidden;
    }}
    .vtus-hero-corner {{
        position: absolute;
        width: 10px;
        height: 10px;
        border-color: #00D9FF;
        border-style: solid;
        opacity: 0.78;
    }}
    .vtus-hc-tl {{ top: 6px; left: 6px; border-width: 2px 0 0 2px; }}
    .vtus-hc-tr {{ top: 6px; right: 6px; border-width: 2px 2px 0 0; }}
    .vtus-hc-bl {{ bottom: 6px; left: 6px; border-width: 0 0 2px 2px; }}
    .vtus-hc-br {{ bottom: 6px; right: 6px; border-width: 0 2px 2px 0; }}
    .vtus-hero-title {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        color: #EAF2FF;
        margin: 0 0 0.22rem 0;
    }}
    .vtus-hero-sub {{
        font-size: 0.89rem;
        color: #B9CDE8;
        margin: 0;
        line-height: 1.48;
    }}
    .vtus-hero-meta {{
        margin-top: 0.55rem;
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.55rem;
    }}
    .vtus-sys-pill {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        letter-spacing: 0.08em;
        color: #00D9FF;
        padding: 0.14rem 0.48rem;
        border-radius: 4px;
        border: 1px solid rgba(0,217,255,0.34);
        background: rgba(0,217,255,0.08);
    }}
    .vtus-status-strip {{
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.3rem 0.68rem;
        border-radius: 6px;
        border: 1px solid rgba(0,217,255,0.3);
        background: rgba(16,24,39,0.78);
        color: #EAF2FF;
        font-size: 0.8rem;
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 0.4rem;
    }}
    .vtus-led-bar {{
        display: inline-flex;
        align-items: center;
        gap: 4px;
    }}
    .vtus-led-sq {{
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 1px;
        background: var(--vtus-accent);
        opacity: 0.94;
    }}
    .vtus-brand-row {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.15rem 0 0.25rem 0;
        min-width: 0;
    }}
    .vtus-brand-name {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        font-size: 1.24rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        line-height: 1.1;
        color: inherit;
    }}
    .vtus-brand-tag {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.65rem;
        color: #00D9FF;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        white-space: nowrap;
    }}

    /* Căn chỉnh đọc Markdown, bảng biểu, code block và KaTeX trên desktop & điện thoại */
    .stChatMessage .stMarkdown {{
        overflow-wrap: anywhere;
        line-height: 1.62;
    }}
    .stChatMessage .stMarkdown table {{
        display: block;
        width: max-content;
        max-width: 100%;
        overflow-x: auto;
        -webkit-overflow-scrolling: touch;
        border-collapse: collapse;
        margin: 0.6rem 0;
    }}
    .stChatMessage .stMarkdown th,
    .stChatMessage .stMarkdown td {{
        border: 1px solid rgba(143,166,196,0.28);
        padding: 0.42rem 0.65rem;
    }}
    .stChatMessage .stMarkdown pre,
    .stChatMessage .katex-display {{
        max-width: 100%;
        overflow-x: auto;
        overflow-y: hidden;
        -webkit-overflow-scrolling: touch;
    }}
    .stChatMessage .stMarkdown blockquote {{
        border-left: 3px solid #00D9FF;
        padding: 0.25rem 0.75rem;
        margin: 0.5rem 0;
        background: rgba(0,217,255,0.06);
        border-radius: 0 6px 6px 0;
    }}

    /* Thanh nhập chat */
    .stChatInput > div {{
        border-color: rgba(0,217,255,0.38) !important;
        border-radius: 10px !important;
    }}

    @media (max-width: 640px) {{
        .vtus-hero-card {{
            flex-direction: column;
            align-items: flex-start;
            padding: 0.9rem;
            gap: 0.7rem;
        }}
        .stChatMessage {{
            padding: 0.5rem 0.65rem;
        }}
        .stChatMessage .stMarkdown th,
        .stChatMessage .stMarkdown td {{
            white-space: nowrap;
            font-size: 0.86rem;
            padding: 0.35rem 0.5rem;
        }}
    }}

    @media (prefers-reduced-motion: reduce) {{
        .vtus-led-sq, .vtus-mascot-img {{
            animation: none !important;
        }}
    }}

    {glow_css}
    {anim_css}
    </style>
    """


def render_brand_header_html(
    *,
    mascot_id: str = "iron_core",
    effects_enabled: bool = True,
    reduced_motion: bool = False,
) -> str:
    st_meta = STATE_META["idle"]
    anim_cls = "vtus-anim" if (effects_enabled and not reduced_motion) else ""
    img = _mascot_img_tag(mascot_id, st_meta["color"], size=36, alt="Biểu tượng VTUS AI")
    return (
        f'<div class="vtus-brand-row {anim_cls} {st_meta["cls"]}" '
        f'style="--vtus-accent:{st_meta["color"]};--vtus-glow:{st_meta["glow"]};">'
        f'{img}'
        f'<div style="min-width:0;">'
        f'<div class="vtus-brand-name">VTUS AI</div>'
        f'<div class="vtus-brand-tag">Multi-Model Core</div>'
        f'</div>'
        f'</div>'
    )


def render_led_status_html(
    state: str = "idle",
    label: str = "",
    *,
    mascot_id: str = "iron_core",
    effects_enabled: bool = True,
    reduced_motion: bool = False,
) -> str:
    st_meta = STATE_META.get(state, STATE_META["idle"])
    display_label = html.escape(label or st_meta["label"])
    anim_cls = "vtus-anim" if (effects_enabled and not reduced_motion) else ""
    img = _mascot_img_tag(mascot_id, st_meta["color"], size=24, alt=display_label)
    leds = "".join('<span class="vtus-led-sq"></span>' for _ in range(5))
    return (
        f'<div class="vtus-status-strip {anim_cls} {st_meta["cls"]}" '
        f'style="--vtus-accent:{st_meta["color"]};--vtus-glow:{st_meta["glow"]};" role="status">'
        f'{img}'
        f'<span class="vtus-led-bar" aria-hidden="true">{leds}</span>'
        f'<span>{display_label}</span>'
        f'</div>'
    )


def render_command_hero_html(
    *,
    mascot_id: str = "iron_core",
    effects_enabled: bool = True,
    reduced_motion: bool = False,
    active_model_label: str = "Auto",
    search_label: str = "Tự động",
) -> str:
    st_meta = STATE_META["idle"]
    anim_cls = "vtus-anim" if (effects_enabled and not reduced_motion) else ""
    img = _mascot_img_tag(mascot_id, st_meta["color"], size=68, alt=f"Nhân vật {MASCOT_OPTIONS.get(mascot_id, 'VTUS AI')}")
    leds = "".join('<span class="vtus-led-sq"></span>' for _ in range(5))
    safe_model = html.escape(active_model_label)
    safe_search = html.escape(search_label)
    mascot_label = html.escape(MASCOT_OPTIONS.get(mascot_id, "VTUS AI"))
    return (
        f'<div class="vtus-hero-card {anim_cls} {st_meta["cls"]}" '
        f'style="--vtus-accent:{st_meta["color"]};--vtus-glow:{st_meta["glow"]};">'
        f'<span class="vtus-hero-corner vtus-hc-tl" aria-hidden="true"></span>'
        f'<span class="vtus-hero-corner vtus-hc-tr" aria-hidden="true"></span>'
        f'<span class="vtus-hero-corner vtus-hc-bl" aria-hidden="true"></span>'
        f'<span class="vtus-hero-corner vtus-hc-br" aria-hidden="true"></span>'
        f'{img}'
        f'<div style="min-width:0;flex:1;">'
        f'<div class="vtus-hero-title">VTUS AI Command Center</div>'
        f'<p class="vtus-hero-sub">'
        f'Đa mô hình · Đa Agent · Trí nhớ chung · Soạn thảo Word &amp; Tạo ảnh Cloudflare.<br>'
        f'Đang chọn: <strong>{safe_model}</strong> · Web: <strong>{safe_search}</strong>'
        f'</p>'
        f'<div class="vtus-hero-meta">'
        f'<span class="vtus-led-bar" aria-label="Trạng thái sẵn sàng">{leds}</span>'
        f'<span class="vtus-sys-pill">SYSTEM READY</span>'
        f'<span class="vtus-sys-pill" style="color:#C4B5FD;border-color:rgba(139,92,246,0.4);background:rgba(139,92,246,0.1);">{mascot_label}</span>'
        f'</div>'
        f'</div>'
        f'</div>'
    )
