from __future__ import annotations

"""
modules/ui_theme.py
Bộ giao diện Futuristic Dark / Light-safe cho VTUS AI (Giai đoạn 6):
- Bảng màu công nghệ (#080D18, #101827, #17243A, #00D9FF, #2563EB, #8B5CF6, #FF4545, #EAF2FF)
- Đèn LED vuông pixel biểu thị trạng thái thực thi (kết hợp màu sắc + nhãn chữ + chuyển động êm)
- Hai nhân vật AI nguyên bản (SVG nhẹ, không dùng tài sản bản quyền):
  * `iron_core`: Aegis Core (phong cách lõi giáp năng lượng & HUD tương lai)
  * `vtus_bot`: VTUS-01 (robot pixel thương hiệu VTUS AI)
  * `minimal`: Chỉ hiển thị lõi LED vuông tối giản
- Hỗ trợ tắt hiệu ứng / giảm chuyển động và tối ưu responsive cho máy tính, tablet, điện thoại.
"""

import html
from typing import Dict

MASCOT_OPTIONS: Dict[str, str] = {
    "iron_core": "Aegis Core (Giáp năng lượng)",
    "vtus_bot": "VTUS-01 (Robot AI)",
    "minimal": "Tối giản (Chỉ LED vuông)",
}

STATE_META: Dict[str, Dict[str, str]] = {
    "idle": {"label": "Sẵn sàng", "color": "#00D9FF", "glow": "rgba(0,217,255,0.35)", "cls": "vtus-st-idle"},
    "thinking": {"label": "Đang suy luận", "color": "#8B5CF6", "glow": "rgba(139,92,246,0.45)", "cls": "vtus-st-thinking"},
    "searching": {"label": "Đang tra cứu Web", "color": "#00D9FF", "glow": "rgba(0,217,255,0.5)", "cls": "vtus-st-searching"},
    "processing": {"label": "Đang xử lý tác vụ", "color": "#2563EB", "glow": "rgba(37,99,235,0.45)", "cls": "vtus-st-processing"},
    "done": {"label": "Hoàn tất", "color": "#22C55E", "glow": "rgba(34,197,94,0.4)", "cls": "vtus-st-done"},
    "error": {"label": "Cảnh báo lỗi", "color": "#FF4545", "glow": "rgba(255,69,69,0.5)", "cls": "vtus-st-error"},
}


def build_futuristic_css(*, effects_enabled: bool = True, reduced_motion: bool = False) -> str:
    """Sinh CSS Futuristic Dark nhẹ, tối ưu hiệu năng và hỗ trợ chế độ giảm chuyển động."""
    anim_css = ""
    if effects_enabled and not reduced_motion:
        anim_css = """
        @keyframes vtusLedPulse {
            0%, 100% { opacity: 0.45; transform: scale(0.95); }
            50% { opacity: 1; transform: scale(1.06); }
        }
        @keyframes vtusLedChase {
            0%, 100% { opacity: 0.28; box-shadow: none; }
            35% { opacity: 1; box-shadow: 0 0 8px var(--vtus-accent); }
        }
        @keyframes vtusCoreFloat {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-2px); }
        }
        .vtus-anim .vtus-led-sq {
            animation: vtusLedChase 1.8s ease-in-out infinite;
        }
        .vtus-anim .vtus-led-sq:nth-child(2) { animation-delay: 0.16s; }
        .vtus-anim .vtus-led-sq:nth-child(3) { animation-delay: 0.32s; }
        .vtus-anim .vtus-led-sq:nth-child(4) { animation-delay: 0.48s; }
        .vtus-anim .vtus-led-sq:nth-child(5) { animation-delay: 0.64s; }
        .vtus-anim.vtus-st-idle .vtus-led-sq {
            animation: vtusLedPulse 3.6s ease-in-out infinite;
        }
        .vtus-anim.vtus-st-done .vtus-led-sq {
            animation: none;
            opacity: 1;
            box-shadow: 0 0 6px rgba(34,197,94,0.45);
        }
        .vtus-anim.vtus-st-error .vtus-led-sq {
            animation: vtusLedPulse 1.6s ease-in-out infinite;
        }
        .vtus-anim .vtus-mascot-svg {
            animation: vtusCoreFloat 4.2s ease-in-out infinite;
        }
        """

    glow_css = ""
    if effects_enabled:
        glow_css = """
        .vtus-hero-card {
            box-shadow: 0 0 0 1px rgba(0,217,255,0.22), 0 12px 32px rgba(8,13,24,0.35), inset 0 1px 0 rgba(255,255,255,0.06);
            backdrop-filter: blur(8px);
        }
        .stChatMessage {
            border: 1px solid rgba(0,217,255,0.14);
            border-radius: 10px;
            background: rgba(16,24,39,0.42);
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.55rem;
        }
        .vtus-led-bar .vtus-led-sq {
            box-shadow: 0 0 6px var(--vtus-glow);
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
        --vtus-glow: rgba(0,217,255,0.35);
    }}

    /* Tương thích khi người dùng chuyển sang Light Mode trong Settings */
    [data-theme="light"] .stChatMessage,
    .stApp[data-theme="light"] .stChatMessage {{
        background: rgba(255,255,255,0.88) !important;
        border-color: #CBD5E1 !important;
    }}

    /* Khung Command Hero & Status Strip */
    .vtus-hero-card {{
        display: flex;
        align-items: center;
        gap: 1rem;
        padding: 1rem 1.2rem;
        border-radius: 10px;
        border: 1px solid rgba(0,217,255,0.28);
        background: linear-gradient(135deg, rgba(16,24,39,0.92), rgba(23,36,58,0.82));
        color: #EAF2FF;
        margin: 0.25rem 0 0.85rem 0;
    }}
    .vtus-hero-title {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        font-size: 1.2rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        color: #EAF2FF;
        margin: 0 0 0.2rem 0;
    }}
    .vtus-hero-sub {{
        font-size: 0.88rem;
        color: #B6CAE4;
        margin: 0;
        line-height: 1.45;
    }}
    .vtus-status-strip {{
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.28rem 0.65rem;
        border-radius: 6px;
        border: 1px solid rgba(0,217,255,0.28);
        background: rgba(16,24,39,0.72);
        color: #EAF2FF;
        font-size: 0.8rem;
        font-family: 'JetBrains Mono', monospace;
        margin-bottom: 0.35rem;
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
        opacity: 0.92;
    }}
    .vtus-brand-row {{
        display: flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.2rem 0 0.35rem 0;
    }}
    .vtus-brand-name {{
        font-family: 'Space Grotesk', 'Inter', sans-serif;
        font-size: 1.3rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        color: inherit;
    }}
    .vtus-brand-tag {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        color: #00D9FF;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }}

    /* Tối ưu đọc Markdown, bảng biểu, code block và KaTeX trên desktop & điện thoại */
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

    /* Tinh chỉnh thanh nhập chat */
    .stChatInput > div {{
        border-color: rgba(0,217,255,0.35) !important;
        border-radius: 10px !important;
    }}

    @media (max-width: 640px) {{
        .vtus-hero-card {{
            flex-direction: column;
            align-items: flex-start;
            padding: 0.85rem;
            gap: 0.65rem;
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
        .vtus-led-sq, .vtus-mascot-svg {{
            animation: none !important;
        }}
    }}

    {glow_css}
    {anim_css}
    </style>
    """


def _mascot_svg(mascot_id: str, accent: str, size: int = 44) -> str:
    """Trả về hình minh họa vector SVG nguyên bản (không dùng ảnh có bản quyền)."""
    if mascot_id == "vtus_bot":
        return (
            f'<svg class="vtus-mascot-svg" width="{size}" height="{size}" viewBox="0 0 48 48" '
            f'fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="23" y="4" width="2" height="6" fill="{accent}"/>'
            f'<rect x="21" y="2" width="6" height="4" rx="1" fill="{accent}"/>'
            f'<rect x="8" y="10" width="32" height="24" rx="4" fill="#101827" stroke="{accent}" stroke-width="2"/>'
            f'<rect x="13" y="16" width="22" height="10" rx="2" fill="#080D18" stroke="#1E3352" stroke-width="1"/>'
            f'<rect x="16" y="19" width="5" height="4" rx="1" fill="{accent}"/>'
            f'<rect x="27" y="19" width="5" height="4" rx="1" fill="{accent}"/>'
            f'<rect x="14" y="36" width="20" height="8" rx="2" fill="#17243A" stroke="{accent}" stroke-width="1.5"/>'
            f'<rect x="18" y="39" width="3" height="2" fill="{accent}"/>'
            f'<rect x="22.5" y="39" width="3" height="2" fill="#8B5CF6"/>'
            f'<rect x="27" y="39" width="3" height="2" fill="{accent}"/>'
            f'</svg>'
        )
    if mascot_id == "minimal":
        return (
            f'<svg class="vtus-mascot-svg" width="{max(22, size // 2)}" height="{max(22, size // 2)}" '
            f'viewBox="0 0 24 24" fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="3" y="3" width="18" height="18" rx="2" fill="#101827" stroke="{accent}" stroke-width="2"/>'
            f'<rect x="8" y="8" width="8" height="8" rx="1" fill="{accent}"/>'
            f'</svg>'
        )
    # Default: iron_core — nguyên bản giáp năng lượng & lõi phản ứng tam giác / HUD
    return (
        f'<svg class="vtus-mascot-svg" width="{size}" height="{size}" viewBox="0 0 48 48" '
        f'fill="none" aria-hidden="true" xmlns="http://www.w3.org/2000/svg">'
        f'<polygon points="24,4 40,12 42,30 24,44 6,30 8,12" fill="#101827" stroke="{accent}" stroke-width="2"/>'
        f'<polygon points="24,9 35,15 36,28 24,38 12,28 13,15" fill="#17243A" stroke="#1E3352" stroke-width="1.2"/>'
        f'<rect x="14" y="18" width="7" height="3" rx="0.5" fill="{accent}"/>'
        f'<rect x="27" y="18" width="7" height="3" rx="0.5" fill="{accent}"/>'
        f'<polygon points="24,24 30,27 24,34 18,27" fill="#080D18" stroke="{accent}" stroke-width="1.6"/>'
        f'<polygon points="24,26.2 27.3,27.8 24,31.6 20.7,27.8" fill="{accent}"/>'
        f'</svg>'
    )


def render_brand_header_html(
    *,
    mascot_id: str = "iron_core",
    effects_enabled: bool = True,
    reduced_motion: bool = False,
) -> str:
    st_meta = STATE_META["idle"]
    anim_cls = "vtus-anim" if (effects_enabled and not reduced_motion) else ""
    svg = _mascot_svg(mascot_id, st_meta["color"], size=34)
    return (
        f'<div class="vtus-brand-row {anim_cls} {st_meta["cls"]}" '
        f'style="--vtus-accent:{st_meta["color"]};--vtus-glow:{st_meta["glow"]};">'
        f'{svg}'
        f'<div>'
        f'<div class="vtus-brand-name">VTUS AI</div>'
        f'<div class="vtus-brand-tag">Multi-Model Command</div>'
        f'</div>'
        f'<div class="vtus-led-bar" aria-label="Trạng thái hệ thống sẵn sàng">'
        f'<span class="vtus-led-sq"></span><span class="vtus-led-sq"></span><span class="vtus-led-sq"></span>'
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
    svg = _mascot_svg(mascot_id, st_meta["color"], size=22)
    leds = "".join('<span class="vtus-led-sq"></span>' for _ in range(5))
    return (
        f'<div class="vtus-status-strip {anim_cls} {st_meta["cls"]}" '
        f'style="--vtus-accent:{st_meta["color"]};--vtus-glow:{st_meta["glow"]};" role="status">'
        f'{svg}'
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
    svg = _mascot_svg(mascot_id, st_meta["color"], size=52)
    leds = "".join('<span class="vtus-led-sq"></span>' for _ in range(5))
    safe_model = html.escape(active_model_label)
    safe_search = html.escape(search_label)
    return (
        f'<div class="vtus-hero-card {anim_cls} {st_meta["cls"]}" '
        f'style="--vtus-accent:{st_meta["color"]};--vtus-glow:{st_meta["glow"]};">'
        f'{svg}'
        f'<div style="min-width:0;flex:1;">'
        f'<div class="vtus-hero-title">VTUS AI Command Center</div>'
        f'<p class="vtus-hero-sub">'
        f'Đa mô hình · Đa Agent · Trí nhớ chung · Soạn thảo Word & Tạo ảnh Cloudflare. '
        f'Đang chọn: <strong>{safe_model}</strong> · Web: <strong>{safe_search}</strong>'
        f'</p>'
        f'<div style="margin-top:0.45rem;" class="vtus-led-bar" aria-label="Trạng thái sẵn sàng">'
        f'{leds}<span style="margin-left:8px;font-size:0.74rem;color:#00D9FF;font-family:\'JetBrains Mono\',monospace;">SYSTEM READY</span>'
        f'</div>'
        f'</div>'
        f'</div>'
    )
