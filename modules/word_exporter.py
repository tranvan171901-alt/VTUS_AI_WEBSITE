from __future__ import annotations

import base64
import html
import io
import math
import re
import unicodedata
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from modules import word_omml

_WORD_INTENT_RE = re.compile(
    r"(?:tạo|xuất|làm|viết|soạn|chuyển|lưu|gửi|đưa|mở|xem|sửa|chỉnh|cập\s*nhật).{0,32}"
    r"\b(?:file\s*word|bản\s*word|tài\s*liệu\s*word|văn\s*bản\s*word|word|docx|\.docx)\b"
    r"|\b(?:file\s*word|bản\s*word|word|docx|\.docx)\b.{0,24}(?:giúp|cho\s*tôi|nhé|được\s*không|bên\s*phải)",
    re.IGNORECASE,
)

_WORD_EDIT_RE = re.compile(
    r"(?:sửa|chỉnh|cập\s*nhật|bổ\s*sung|thêm|rút\s*gọn|viết\s*lại|hoàn\s*thiện|đổi).{0,32}"
    r"\b(?:word|tài\s*liệu|văn\s*bản|báo\s*cáo|đơn|hợp\s*đồng|kế\s*hoạch|nội\s*dung\s*trên|khung\s*bên\s*phải)\b",
    re.IGNORECASE,
)

WORD_FONT_OPTIONS: dict[str, dict[str, str]] = {
    "Times New Roman": {
        "label": "Times New Roman (Chuẩn hành chính)",
        "docx_font": "Times New Roman",
        "css_font": "'Times New Roman', 'Cambria Math', 'DejaVu Serif', Georgia, serif",
    },
    "Calibri": {
        "label": "Calibri (Chuẩn Microsoft Word)",
        "docx_font": "Calibri",
        "css_font": "'Calibri', 'Cambria Math', 'Segoe UI Symbol', 'DejaVu Sans', sans-serif",
    },
    "Arial": {
        "label": "Arial (Sạch, dễ đọc)",
        "docx_font": "Arial",
        "css_font": "'Arial', 'Segoe UI Symbol', 'DejaVu Sans', sans-serif",
    },
    "Cambria": {
        "label": "Cambria (Đẹp cho toán & học thuật)",
        "docx_font": "Cambria",
        "css_font": "'Cambria', 'Cambria Math', 'Times New Roman', 'DejaVu Serif', serif",
    },
    "Georgia": {
        "label": "Georgia (Trang trọng)",
        "docx_font": "Georgia",
        "css_font": "'Georgia', 'Cambria Math', 'DejaVu Serif', serif",
    },
    "DejaVu Sans": {
        "label": "DejaVu Sans (Đầy đủ kí hiệu toán)",
        "docx_font": "DejaVu Sans",
        "css_font": "'DejaVu Sans', 'Segoe UI Symbol', 'Arial Unicode MS', sans-serif",
    },
    "Courier New": {
        "label": "Courier New (Mã nguồn / đơn cách)",
        "docx_font": "Courier New",
        "css_font": "'Courier New', 'DejaVu Sans Mono', monospace",
    },
}

WORD_FONT_SIZES: list[float] = [9, 10, 10.5, 11, 11.5, 12, 13, 14, 16, 18, 20, 22, 24]

_LATEX_SYMBOL_MAP: list[tuple[str, str]] = [
    (r"\Leftrightarrow", "⇔"),
    (r"\leftrightarrow", "↔"),
    (r"\Rightarrow", "⇒"),
    (r"\rightarrow", "→"),
    (r"\Leftarrow", "⇐"),
    (r"\leftarrow", "←"),
    (r"\subseteq", "⊆"),
    (r"\supseteq", "⊇"),
    (r"\subset", "⊂"),
    (r"\supset", "⊃"),
    (r"\notin", "∉"),
    (r"\infty", "∞"),
    (r"\approx", "≈"),
    (r"\equiv", "≡"),
    (r"\forall", "∀"),
    (r"\exists", "∃"),
    (r"\partial", "∂"),
    (r"\nabla", "∇"),
    (r"\times", "×"),
    (r"\cdot", "·"),
    (r"\div", "÷"),
    (r"\leq", "≤"),
    (r"\geq", "≥"),
    (r"\neq", "≠"),
    (r"\pm", "±"),
    (r"\mp", "∓"),
    (r"\sum", "∑"),
    (r"\prod", "∏"),
    (r"\int", "∫"),
    (r"\cup", "∪"),
    (r"\cap", "∩"),
    (r"\perp", "⊥"),
    (r"\parallel", "∥"),
    (r"\angle", "∠"),
    (r"\degree", "°"),
    (r"\circ", "°"),
    (r"\to", "→"),
    (r"\in", "∈"),
    (r"\le", "≤"),
    (r"\ge", "≥"),
    (r"\ne", "≠"),
    # Greek uppercase
    (r"\Alpha", "Α"), (r"\Beta", "Β"), (r"\Gamma", "Γ"), (r"\Delta", "Δ"),
    (r"\Theta", "Θ"), (r"\Lambda", "Λ"), (r"\Xi", "Ξ"), (r"\Pi", "Π"),
    (r"\Sigma", "Σ"), (r"\Phi", "Φ"), (r"\Psi", "Ψ"), (r"\Omega", "Ω"),
    # Greek lowercase
    (r"\alpha", "α"), (r"\beta", "β"), (r"\gamma", "γ"), (r"\delta", "δ"),
    (r"\varepsilon", "ε"), (r"\epsilon", "ε"), (r"\zeta", "ζ"), (r"\eta", "η"),
    (r"\theta", "θ"), (r"\iota", "ι"), (r"\kappa", "κ"), (r"\lambda", "λ"),
    (r"\mu", "μ"), (r"\nu", "ν"), (r"\xi", "ξ"), (r"\pi", "π"),
    (r"\rho", "ρ"), (r"\sigma", "σ"), (r"\tau", "τ"), (r"\upsilon", "υ"),
    (r"\varphi", "φ"), (r"\phi", "φ"), (r"\chi", "χ"), (r"\psi", "ψ"),
    (r"\omega", "ω"),
]

_SUP_MAP = str.maketrans("0123456789+-=()ni", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ")
_SUB_MAP = str.maketrans("0123456789+-=()aeoxhklmnpst", "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ")
_FENCED_CODE_SPLIT_RE = re.compile(r"(```[\s\S]*?```)")
_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MATHBB_MAP = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ"}


def _convert_latex_expr(expr: str) -> str:
    s = (expr or "").strip()
    if not s:
        return ""
    # Khử double-escape lỗi từ LLM như \\frac -> \frac, \\alpha -> \alpha
    s = re.sub(r"\\\\(?=[A-Za-z])", r"\\", s)
    s = re.sub(r"\\mathbb\s*\{([A-Z])\}", lambda m: _MATHBB_MAP.get(m.group(1), m.group(1)), s)
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit|mathsf|mathcal|operatorname)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:vec|hat|bar|overline|tilde)\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:left|right|big|Big|bigg|Bigg)\s*", "", s)
    s = re.sub(r"\\(?:quad|qquad|,|;|:|!)", " ", s)
    s = re.sub(r"\\lim\s*_\s*\{([^{}]*)\}", r"lim(\1)", s)
    s = re.sub(r"\\sqrt\s*\[([^\]]+)\]\s*\{([^{}]*)\}", r"(\1)√(\2)", s)
    for _ in range(4):
        s_prev = s
        s = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1/\2)", s)
        s = re.sub(r"\\dfrac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1/\2)", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", s)
        if s == s_prev:
            break
    for cmd, uni in _LATEX_SYMBOL_MAP:
        s = re.sub(re.escape(cmd) + r"(?![A-Za-z])", uni, s)
    s = re.sub(r"\^\s*\{([0-9+\-=()ni]+)\}", lambda m: m.group(1).translate(_SUP_MAP), s)
    s = re.sub(r"\^\s*([0-9n])", lambda m: m.group(1).translate(_SUP_MAP), s)
    s = re.sub(r"_\s*\{([0-9+\-=()aeoxhklmnpst]+)\}", lambda m: m.group(1).translate(_SUB_MAP), s)
    s = re.sub(r"_\s*([0-9])", lambda m: m.group(1).translate(_SUB_MAP), s)
    # Dọn các lệnh LaTeX lỗi/dở dang còn sót lại
    s = re.sub(r"\\(?:begin|end)\s*\{[^}]*\}", "", s)
    s = s.replace(r"\\", " ").replace("{", "").replace("}", "")
    s = re.sub(r"\\(?=[A-Za-z])", "", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_math_unicode(text: str) -> str:
    """
    Chuyển kí hiệu LaTeX ($...$, $$...$$, \\[...\\], \\(...\\), \\alpha, \\frac, \\leq, mũ/chỉ số...)
    sang kí tự Unicode toán học chuẩn để Word (.docx) và A4 preview hiển thị đẹp mọi nơi,
    không làm hỏng code block.
    """
    if not text:
        return ""
    parts = _FENCED_CODE_SPLIT_RE.split(text)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        seg = part
        seg = re.sub(r"\\\[\s*([\s\S]*?)\s*\\\]", lambda m: _convert_latex_expr(m.group(1)), seg)
        seg = re.sub(r"\\\(\s*([\s\S]*?)\s*\\\)", lambda m: _convert_latex_expr(m.group(1)), seg)
        seg = re.sub(r"\$\$\s*([\s\S]*?)\s*\$\$", lambda m: _convert_latex_expr(m.group(1)), seg)
        seg = re.sub(r"(?<!\$)\$([^$\n]+?)\$(?!\$)", lambda m: _convert_latex_expr(m.group(1)), seg)
        # Dọn ký tự double-escape & lệnh LaTeX lỗi đứng rời ngoài $...$
        if "\\" in seg:
            seg = re.sub(r"\\\\(?=[A-Za-z])", r"\\", seg)
            seg = re.sub(r"\\(?:frac|dfrac)\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1/\2)", seg)
            seg = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", seg)
            seg = re.sub(r"\\(?:text|mathrm|mathbf|mathit)\s*\{([^{}]*)\}", r"\1", seg)
            seg = re.sub(r"\\mathbb\s*\{([A-Z])\}", lambda m: _MATHBB_MAP.get(m.group(1), m.group(1)), seg)
            for cmd, uni in _LATEX_SYMBOL_MAP:
                if cmd in seg:
                    seg = re.sub(re.escape(cmd) + r"(?![A-Za-z])", uni, seg)
        # Khử cặp $ hoặc $$ lẻ loi chưa đóng nếu dòng đó chỉ có 1 dấu $$ lỗi
        if seg.count("$$") % 2 == 1:
            seg = seg.replace("$$", "")
        out.append(seg)
    return "".join(out)


def sanitize_text_for_docx(text: str, *, preserve_math: bool = False) -> str:
    """
    Dọn sạch chuỗi trước khi ghi vào file .docx / A4 preview:
    - Loại ký tự điều khiển không hợp lệ với XML.
    - Chuyển HTML <br>, <sub>, <sup> ngoài code block; giữ <u>...</u> và <p align="...">...</p>.
    - Nếu preserve_math=False: chuyển toàn bộ LaTeX sang Unicode sạch.
    - Nếu preserve_math=True: giữ biểu thức toán hợp lệ để xuất OMML native (<m:oMath>) cho Microsoft Word.
    """
    if not text:
        return ""
    cleaned = _XML_ILLEGAL_RE.sub("", str(text))
    parts = _FENCED_CODE_SPLIT_RE.split(cleaned)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            out.append(part)
            continue
        seg = part
        seg = re.sub(r"(?i)<br\s*/?>", "\n", seg)
        seg = re.sub(r"(?i)<sub>\s*([0-9+\-=()aeoxhklmnpst]+)\s*</sub>", lambda m: m.group(1).translate(_SUB_MAP), seg)
        seg = re.sub(r"(?i)<sup>\s*([0-9+\-=()ni]+)\s*</sup>", lambda m: m.group(1).translate(_SUP_MAP), seg)
        seg = re.sub(r"(?i)</?(?:strong|b)>", "**", seg)
        seg = re.sub(r"(?i)</?(?:em|i)>", "*", seg)
        # Giữ lại <u>...</u> và <p align="left|center|right|justify">...</p>
        seg = re.sub(
            r'(?i)<(?!/?(?:u|p\s+align="(?:left|center|right|justify)"|/p)(?=[\s>/]))[^>]{1,40}>',
            "",
            seg,
        )
        if preserve_math:
            # Vẫn sửa double-escape lỗi và khử $$ lẻ loi trước khi parser OMML đọc
            seg = re.sub(r"\\\\(?=[A-Za-z])", r"\\", seg)
            if seg.count("$$") % 2 == 1:
                seg = seg.replace("$$", "")
        out.append(seg)
    joined = "".join(out)
    return joined if preserve_math else normalize_math_unicode(joined)


_ALIGN_WRAP_RE = re.compile(
    r'^\s*<p\s+align="(left|center|right|justify)"\s*>([\s\S]*?)</p>\s*$',
    re.IGNORECASE,
)
_MD_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)\s]+)\)\s*$")
_ALIGN_TO_DOCX = {
    "left": WD_ALIGN_PARAGRAPH.LEFT,
    "center": WD_ALIGN_PARAGRAPH.CENTER,
    "right": WD_ALIGN_PARAGRAPH.RIGHT,
    "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
}


def _parse_aligned_line(line: str) -> tuple[str | None, str]:
    m = _ALIGN_WRAP_RE.match(line or "")
    if m:
        return m.group(1).lower(), m.group(2).strip()
    return None, (line or "").strip()


def _decode_embedded_image(src: str, image_store: dict[str, bytes] | None = None) -> bytes | None:
    """Giải mã an toàn ảnh base64 data URI hoặc ảnh từ image_store để nhúng vào Word (.docx)."""
    s = (src or "").strip()
    if image_store and s in image_store:
        return image_store[s]
    if s.startswith("data:image/"):
        m = re.match(r"^data:image/(?:png|jpe?g|webp|gif);base64,(.+)$", s, re.IGNORECASE | re.DOTALL)
        if m:
            try:
                return base64.b64decode(m.group(1).strip())
            except Exception:
                return None
    return None


def _is_safe_img_src(src: str) -> bool:
    s = (src or "").strip()
    return bool(
        re.match(r"^data:image/(?:png|jpe?g|webp|gif);base64,", s, re.IGNORECASE)
        or s.startswith(("https://", "http://"))
    )


def _apply_run_font(run: Any, font_name: str) -> None:
    """Gán đầy đủ font XML (ascii, hAnsi, cs, eastAsia) để Word giữ đúng font tiếng Việt & kí hiệu toán."""
    run.font.name = font_name
    try:
        r_pr = run._r.get_or_add_rPr()
        r_fonts = r_pr.find(qn("w:rFonts"))
        if r_fonts is None:
            r_fonts = OxmlElement("w:rFonts")
            r_pr.insert(0, r_fonts)
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            r_fonts.set(qn(attr), font_name)
    except Exception:
        pass


def _resolve_typography(
    style_preset: str,
    font_family: str | None = None,
    font_size_pt: float | None = None,
) -> tuple[dict[str, Any], str, str, float]:
    preset = WORD_STYLE_PRESETS.get(style_preset, WORD_STYLE_PRESETS["classic"])
    if font_family and font_family in WORD_FONT_OPTIONS:
        docx_font = WORD_FONT_OPTIONS[font_family]["docx_font"]
        css_font = WORD_FONT_OPTIONS[font_family]["css_font"]
    else:
        docx_font = preset["docx_font"]
        css_font = WORD_FONT_OPTIONS.get(docx_font, {}).get("css_font", preset["css_font"])
    eff_size = float(font_size_pt) if font_size_pt and 8 <= float(font_size_pt) <= 32 else float(preset["size_pt"])
    return preset, docx_font, css_font, eff_size


WORD_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "classic": {
        "label": "Hành chính (Times New Roman 13pt)",
        "docx_font": "Times New Roman",
        "css_font": "'Times New Roman', Georgia, serif",
        "size_pt": 13,
        "line_spacing": 1.35,
        "accent_hex": "1E3A5F",
        "heading_hex": "111827",
    },
    "modern": {
        "label": "Hiện đại (Calibri / Sans 11.5pt)",
        "docx_font": "Calibri",
        "css_font": "'Calibri', 'Inter', 'Segoe UI', sans-serif",
        "size_pt": 11.5,
        "line_spacing": 1.25,
        "accent_hex": "4F46E5",
        "heading_hex": "1E1B4B",
    },
    "academic": {
        "label": "Học thuật (Times New Roman 1.5x)",
        "docx_font": "Times New Roman",
        "css_font": "'Times New Roman', Georgia, serif",
        "size_pt": 13,
        "line_spacing": 1.5,
        "accent_hex": "1F2937",
        "heading_hex": "111827",
    },
}


def wants_word_file(prompt: str) -> bool:
    """Kiểm tra người dùng có đang yêu cầu tạo/xuất file Word không."""
    return bool(_WORD_INTENT_RE.search(prompt or ""))


def wants_word_edit(prompt: str, has_active_doc: bool = False) -> bool:
    """Kiểm tra người dùng có đang yêu cầu chỉnh sửa tài liệu Word đang mở không."""
    if not has_active_doc:
        return False
    return bool(wants_word_file(prompt) or _WORD_EDIT_RE.search(prompt or ""))


def _strip_markdown_inline(text: str) -> str:
    cleaned = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text or "")
    cleaned = cleaned.replace("***", "").replace("**", "").replace("`", "")
    cleaned = re.sub(r"(?<!\*)\*(?!\*)([^*]+)\*(?!\*)", r"\1", cleaned)
    return cleaned.strip()


def extract_word_title_and_body(
    markdown_text: str,
    default_title: str = "Tài liệu VTUS AI",
    *,
    preserve_math: bool = False,
) -> tuple[str, str]:
    """Tách tiêu đề chính và chuẩn hóa nội dung Markdown cho tài liệu Word."""
    raw = (markdown_text or "").strip()
    try:
        from modules.output_formatter import normalize_markdown_output

        raw = normalize_markdown_output(raw)
    except Exception:
        pass
    raw = sanitize_text_for_docx(raw, preserve_math=preserve_math)
    tag_match = re.search(r"<vtus_word(?:\s+title=\"([^\"]*)\")?\s*>([\s\S]*?)</vtus_word>", raw, re.IGNORECASE)
    tagged_title = ""
    if tag_match:
        tagged_title = (tag_match.group(1) or "").strip()
        raw = (tag_match.group(2) or "").strip()

    # Chuẩn hóa phần nguồn tham khảo cuối bài (nếu có) thành heading gọn gàng
    raw = re.sub(
        r"\n+---\n+\*\*Nguồn tham khảo:\*\*\n+",
        "\n\n## Nguồn tham khảo\n\n",
        raw,
    )

    title = tagged_title
    if not title:
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = _strip_markdown_inline(stripped[2:])
                break
            if stripped.startswith("## ") and not title:
                title = _strip_markdown_inline(stripped[3:])
                break
    return (title or default_title).strip(), raw


def suggest_word_filename(title: str, default_name: str = "VTUS_AI_Document") -> str:
    """Tạo tên file .docx an toàn từ tiêu đề tiếng Việt."""
    raw = (title or "").strip()
    if not raw:
        return f"{default_name}.docx"
    # Chuyển Đ/đ trước khi normalize NFD
    raw = raw.replace("Đ", "D").replace("đ", "d")
    nfkd = unicodedata.normalize("NFKD", raw)
    ascii_text = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    slug = re.sub(r"[^A-Za-z0-9]+", "_", ascii_text).strip("_")
    slug = slug[:64].strip("_") or default_name
    return f"{slug}.docx"


def count_document_stats(markdown_text: str) -> dict[str, int]:
    """Ước tính số từ, số ký tự, số mục và số trang A4."""
    text = (markdown_text or "").strip()
    plain = re.sub(r"[#*`>\-|_]+", " ", text)
    words = len(re.findall(r"\S+", plain))
    headings = sum(1 for ln in text.splitlines() if ln.strip().startswith("#"))
    est_pages = max(1, math.ceil(words / 350)) if words else 1
    return {
        "words": words,
        "chars": len(text),
        "headings": headings,
        "est_pages": est_pages,
    }


def _hex_to_rgb(hex_color: str) -> RGBColor:
    clean = hex_color.lstrip("#")
    return RGBColor(int(clean[0:2], 16), int(clean[2:4], 16), int(clean[4:6], 16))


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table: Any, border_hex: str = "CBD5E1") -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'<w:right w:val="single" w:sz="6" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _set_paragraph_left_border(p: Any, color_hex: str = "4F46E5", fill_hex: str = "F8FAFC") -> None:
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="18" w:space="10" w:color="{color_hex}"/>'
        "</w:pBdr>"
    )
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    p_pr.append(p_bdr)
    p_pr.append(shd)


def _set_paragraph_bottom_rule(p: Any, color_hex: str = "CBD5E1") -> None:
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="6" w:space="4" w:color="{color_hex}"/>'
        "</w:pBdr>"
    )
    p_pr.append(p_bdr)


_INLINE_TOKEN_RE = re.compile(
    r"(\*\*\*[^*\n]+?\*\*\*|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|<u>[^<\n]+?</u>|`[^`\n]+?`|\[[^\]]+?\]\([^)]+?\))",
    re.IGNORECASE,
)


def _add_formatted_runs(
    p: Any,
    text: str,
    font_name: str = "Times New Roman",
    base_size_pt: float = 13,
    *,
    use_omml: bool = False,
) -> None:
    """Chuyển các định dạng inline (***bold italic***, **bold**, *italic*, <u>, `code`, link, math OMML) sang run."""
    if use_omml:
        segments = word_omml.split_text_and_math(text or "")
        for kind, val in segments:
            if kind == "math":
                p._p.append(word_omml.build_omath_element(val))
            elif val:
                _add_formatted_runs(p, val, font_name, base_size_pt, use_omml=False)
        return

    pos = 0
    for m in _INLINE_TOKEN_RE.finditer(text or ""):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            _apply_run_font(r, font_name)
        tok = m.group(0)
        if tok.startswith("***") and tok.endswith("***") and len(tok) > 6:
            r = p.add_run(tok[3:-3])
            r.bold = True
            r.italic = True
            _apply_run_font(r, font_name)
        elif tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = p.add_run(tok[2:-2])
            r.bold = True
            _apply_run_font(r, font_name)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            r = p.add_run(tok[1:-1])
            r.italic = True
            _apply_run_font(r, font_name)
        elif tok.lower().startswith("<u>") and tok.lower().endswith("</u>") and len(tok) > 7:
            r = p.add_run(tok[3:-4])
            r.underline = True
            _apply_run_font(r, font_name)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = p.add_run(tok[1:-1])
            _apply_run_font(r, "DejaVu Sans Mono")
            r.font.size = Pt(max(9.5, base_size_pt - 1.5))
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        elif tok.startswith("[") and "](" in tok and tok.endswith(")"):
            lbl, _, url = tok[1:-1].partition("](")
            r = p.add_run(lbl)
            _apply_run_font(r, font_name)
            r.font.color.rgb = RGBColor(0x25, 0x63, 0xEB)
            r.underline = True
            if url and not url.startswith("#"):
                r_url = p.add_run(f" ({url})")
                _apply_run_font(r_url, font_name)
                r_url.font.size = Pt(max(9.0, base_size_pt - 2))
                r_url.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        pos = m.end()

    if pos < len(text or ""):
        r = p.add_run((text or "")[pos:])
        _apply_run_font(r, font_name)


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.endswith("|") and s.count("|") >= 2


def _is_table_separator(line: str) -> bool:
    s = line.strip().strip("|").strip()
    if not s:
        return False
    cells = [c.strip() for c in s.split("|")]
    return all(bool(re.match(r"^:?-{2,}:?$", c)) for c in cells)


def _split_table_cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def _add_page_number_field(run: Any) -> None:
    fld_char_begin = OxmlElement("w:fldChar")
    fld_char_begin.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char_separate = OxmlElement("w:fldChar")
    fld_char_separate.set(qn("w:fldCharType"), "separate")
    fld_char_end = OxmlElement("w:fldChar")
    fld_char_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char_begin)
    run._r.append(instr_text)
    run._r.append(fld_char_separate)
    run._r.append(fld_char_end)


def _create_decimal_list_num_id(doc: Any, *, start_at: int = 1) -> int | None:
    """
    Tạo định nghĩa danh sách đánh số thập phân (1., 2., 3., ...) riêng biệt trong XML numbering.xml
    để Microsoft Word / LibreOffice / Google Docs luôn tự tăng 1, 2, 3 và không bị lặp '1. 1. 1.'.
    """
    try:
        numbering_elm = doc.part.numbering_part.numbering_definitions._numbering
        existing_abs = [
            int(el.get(qn("w:abstractNumId")))
            for el in numbering_elm.findall(qn("w:abstractNum"))
            if (el.get(qn("w:abstractNumId")) or "").isdigit()
        ]
        existing_num = [
            int(el.get(qn("w:numId")))
            for el in numbering_elm.findall(qn("w:num"))
            if (el.get(qn("w:numId")) or "").isdigit()
        ]
        abs_id = (max(existing_abs) + 1) if existing_abs else 100
        num_id = (max(existing_num) + 1) if existing_num else 100

        abs_xml = parse_xml(
            f'<w:abstractNum {nsdecls("w")} w:abstractNumId="{abs_id}">'
            f'  <w:multiLevelType w:val="singleLevel"/>'
            f'  <w:lvl w:ilvl="0">'
            f'    <w:start w:val="{max(1, int(start_at))}"/>'
            f'    <w:numFmt w:val="decimal"/>'
            f'    <w:lvlText w:val="%1."/>'
            f'    <w:lvlJc w:val="left"/>'
            f'    <w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr>'
            f'  </w:lvl>'
            f'</w:abstractNum>'
        )
        num_xml = parse_xml(
            f'<w:num {nsdecls("w")} w:numId="{num_id}">'
            f'  <w:abstractNumId w:val="{abs_id}"/>'
            f'</w:num>'
        )
        # Đặt abstractNum trước các thẻ w:num (chuẩn OOXML)
        first_num = numbering_elm.find(qn("w:num"))
        if first_num is not None:
            first_num.addprevious(abs_xml)
        else:
            numbering_elm.append(abs_xml)
        numbering_elm.append(num_xml)
        return num_id
    except Exception:
        return None


def _attach_list_num_pr(p: Any, num_id: int | None, ilvl: int = 0) -> None:
    if num_id is None:
        return
    try:
        p_pr = p._p.get_or_add_pPr()
        old = p_pr.find(qn("w:numPr"))
        if old is not None:
            p_pr.remove(old)
        num_pr = parse_xml(
            f'<w:numPr {nsdecls("w")}>'
            f'  <w:ilvl w:val="{ilvl}"/>'
            f'  <w:numId w:val="{num_id}"/>'
            f'</w:numPr>'
        )
        p_pr.append(num_pr)
    except Exception:
        pass


def _next_non_empty_line(lines: list[str], start_idx: int) -> str:
    j = start_idx
    while j < len(lines):
        s = lines[j].strip()
        if s:
            return s
        j += 1
    return ""


def _is_numbered_line(line: str) -> bool:
    return bool(re.match(r"^\d+\.\s+", (line or "").strip()))


def _is_bullet_line(line: str) -> bool:
    return bool(re.match(r"^[-*•]\s+", (line or "").strip()))


def markdown_to_docx_bytes(
    markdown_text: str,
    default_title: str = "Tài liệu VTUS AI",
    style_preset: str = "classic",
    include_header_footer: bool = True,
    font_family: str | None = None,
    font_size_pt: float | None = None,
    use_omml: bool = True,
    image_store: dict[str, bytes] | None = None,
) -> bytes:
    """
    Chuyển văn bản Markdown sang file Word (.docx) chuẩn A4.
    Hỗ trợ: font/cỡ chữ tùy chọn, bảng biểu, ảnh nhúng trực tiếp, căn lề từng đoạn,
    gạch chân thật, và công thức toán OMML native sửa được trong Word Equation Editor.
    """
    preset, font_name, _, size_pt = _resolve_typography(
        style_preset, font_family=font_family, font_size_pt=font_size_pt
    )
    line_spacing = float(preset["line_spacing"])
    accent_rgb = _hex_to_rgb(preset["accent_hex"])
    heading_rgb = _hex_to_rgb(preset["heading_hex"])

    title, clean_md = extract_word_title_and_body(
        markdown_text, default_title=default_title, preserve_math=use_omml
    )
    doc = Document()

    # Cài khổ giấy A4 & lề thoáng chuẩn văn bản hành chính Việt Nam (Nghị định 30/2020/NĐ-CP)
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)

    if include_header_footer:
        header_p = section.header.paragraphs[0]
        header_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = header_p.add_run(title[:80])
        hr.font.name = font_name
        hr.font.size = Pt(9.5)
        hr.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

        footer_p = section.footer.paragraphs[0]
        footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr1 = footer_p.add_run("VTUS AI · Trang ")
        fr1.font.name = font_name
        fr1.font.size = Pt(9.5)
        fr1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        fr_page = footer_p.add_run()
        fr_page.font.name = font_name
        fr_page.font.size = Pt(9.5)
        fr_page.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        _add_page_number_field(fr_page)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = font_name
    normal_style.font.size = Pt(size_pt)
    normal_style.paragraph_format.line_spacing = line_spacing
    normal_style.paragraph_format.space_after = Pt(6)

    for lvl, sz, col in (
        ("Heading 1", size_pt + 5, accent_rgb),
        ("Heading 2", size_pt + 2.5, heading_rgb),
        ("Heading 3", size_pt + 1, heading_rgb),
        ("Heading 4", size_pt, heading_rgb),
    ):
        if lvl in doc.styles:
            st_h = doc.styles[lvl]
            st_h.font.name = font_name
            st_h.font.size = Pt(sz)
            st_h.font.bold = True
            st_h.font.color.rgb = col
            st_h.paragraph_format.space_before = Pt(10)
            st_h.paragraph_format.space_after = Pt(4)

    lines = clean_md.splitlines()
    has_heading = any(ln.strip().startswith("#") for ln in lines)
    if not has_heading and title:
        h = doc.add_heading(title, level=1)
        h.alignment = WD_ALIGN_PARAGRAPH.LEFT

    i = 0
    n = len(lines)
    active_ol_num_id: int | None = None
    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()

        if not stripped:
            # Giữ nguyên numId nếu dòng tiếp theo có chữ vẫn là danh sách đánh số
            nxt = _next_non_empty_line(lines, i + 1)
            _, nxt_body = _parse_aligned_line(nxt)
            if not _is_numbered_line(nxt_body):
                active_ol_num_id = None
            i += 1
            continue

        # Căn lề riêng cho đoạn nếu có wrapper <p align="...">...</p>
        para_align_name, stripped = _parse_aligned_line(stripped)
        if not stripped:
            i += 1
            continue

        if not _is_numbered_line(stripped):
            active_ol_num_id = None

        # Hình ảnh nhúng ![alt](data:image/...;base64,...) hoặc từ image_store
        img_m = _MD_IMAGE_RE.match(stripped)
        if img_m:
            alt_txt, img_src = img_m.group(1).strip(), img_m.group(2).strip()
            img_bytes = _decode_embedded_image(img_src, image_store=image_store)
            if img_bytes:
                p_img = doc.add_paragraph()
                p_img.alignment = _ALIGN_TO_DOCX.get(para_align_name or "center", WD_ALIGN_PARAGRAPH.CENTER)
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(2)
                try:
                    p_img.add_run().add_picture(io.BytesIO(img_bytes), width=Cm(14.5))
                except Exception:
                    p_img.add_run(f"[Hình ảnh: {alt_txt or 'ảnh'}]")
                if alt_txt and alt_txt.lower() not in ("ảnh", "ảnh dán", "image"):
                    p_cap = doc.add_paragraph()
                    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_cap.paragraph_format.space_after = Pt(6)
                    r_cap = p_cap.add_run(alt_txt)
                    r_cap.italic = True
                    _apply_run_font(r_cap, font_name)
                    r_cap.font.size = Pt(max(9.5, size_pt - 2))
                    r_cap.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
                i += 1
                continue

        # Công thức toán dạng khối ($$...$$ hoặc \[...\]) -> OMML <m:oMathPara> căn giữa
        if use_omml and (
            (stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4)
            or (stripped.startswith(r"\[") and stripped.endswith(r"\]") and len(stripped) > 4)
        ):
            expr = stripped[2:-2].strip()
            p_eq = doc.add_paragraph()
            p_eq.alignment = _ALIGN_TO_DOCX.get(para_align_name or "center", WD_ALIGN_PARAGRAPH.CENTER)
            p_eq.paragraph_format.space_before = Pt(4)
            p_eq.paragraph_format.space_after = Pt(6)
            p_eq._p.append(word_omml.build_omath_para_element(expr))
            i += 1
            continue

        # Code block ```...```
        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.4)
            p.paragraph_format.right_indent = Cm(0.4)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            _set_paragraph_left_border(p, color_hex="94A3B8", fill_hex="F1F5F9")
            r = p.add_run("\n".join(code_lines))
            r.font.name = "Consolas"
            r.font.size = Pt(max(9.5, size_pt - 2))
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
            continue

        # Markdown Table
        if _is_table_row(stripped) and i + 1 < n and _is_table_separator(lines[i + 1]):
            headers = _split_table_cells(stripped)
            i += 2
            rows_data: list[list[str]] = []
            while i < n and _is_table_row(lines[i]):
                rows_data.append(_split_table_cells(lines[i]))
                i += 1
            ncols = max(len(headers), max((len(r) for r in rows_data), default=0))
            if ncols > 0:
                table = doc.add_table(rows=1 + len(rows_data), cols=ncols)
                table.alignment = WD_TABLE_ALIGNMENT.CENTER
                _set_table_borders(table)
                for c_idx in range(ncols):
                    cell = table.rows[0].cells[c_idx]
                    _set_cell_shading(cell, "EEF2FF" if style_preset == "modern" else "F1F5F9")
                    p_cell = cell.paragraphs[0]
                    p_cell.paragraph_format.space_after = Pt(2)
                    p_cell.paragraph_format.space_before = Pt(2)
                    txt = headers[c_idx] if c_idx < len(headers) else ""
                    _add_formatted_runs(p_cell, f"**{_strip_markdown_inline(txt)}**", font_name, size_pt - 1)
                for r_idx, row_vals in enumerate(rows_data, start=1):
                    for c_idx in range(ncols):
                        cell = table.rows[r_idx].cells[c_idx]
                        p_cell = cell.paragraphs[0]
                        p_cell.paragraph_format.space_after = Pt(2)
                        p_cell.paragraph_format.space_before = Pt(2)
                        txt = row_vals[c_idx] if c_idx < len(row_vals) else ""
                        _add_formatted_runs(p_cell, txt, font_name, size_pt - 1, use_omml=use_omml)
                spacer = doc.add_paragraph()
                spacer.paragraph_format.space_after = Pt(2)
            continue

        # Horizontal rule
        if re.match(r"^(?:---|___|\*\*\*)\s*$", stripped):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(6)
            _set_paragraph_bottom_rule(p)
            i += 1
            continue

        # Headings
        if stripped.startswith("#### "):
            h_el = doc.add_heading(_strip_markdown_inline(stripped[5:]), level=4)
            if para_align_name in _ALIGN_TO_DOCX:
                h_el.alignment = _ALIGN_TO_DOCX[para_align_name]
        elif stripped.startswith("### "):
            h_el = doc.add_heading(_strip_markdown_inline(stripped[4:]), level=3)
            if para_align_name in _ALIGN_TO_DOCX:
                h_el.alignment = _ALIGN_TO_DOCX[para_align_name]
        elif stripped.startswith("## "):
            h_el = doc.add_heading(_strip_markdown_inline(stripped[3:]), level=2)
            if para_align_name in _ALIGN_TO_DOCX:
                h_el.alignment = _ALIGN_TO_DOCX[para_align_name]
        elif stripped.startswith("# "):
            h_el = doc.add_heading(_strip_markdown_inline(stripped[2:]), level=1)
            if para_align_name in _ALIGN_TO_DOCX:
                h_el.alignment = _ALIGN_TO_DOCX[para_align_name]
        elif stripped.startswith("> "):
            quote_lines = [stripped[2:].strip()]
            while i + 1 < n and lines[i + 1].strip().startswith("> "):
                i += 1
                quote_lines.append(lines[i].strip()[2:].strip())
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(6)
            _set_paragraph_left_border(p, color_hex=preset["accent_hex"], fill_hex="F8FAFC")
            _add_formatted_runs(p, " ".join(quote_lines), font_name, size_pt, use_omml=use_omml)
        elif re.match(r"^[-*•]\s+", stripped):
            indent_spaces = len(raw_line) - len(raw_line.lstrip(" "))
            item_text = re.sub(r"^[-*•]\s+", "", stripped)
            p = doc.add_paragraph(style="List Bullet")
            if indent_spaces >= 2:
                p.paragraph_format.left_indent = Cm(1.2)
            if para_align_name in _ALIGN_TO_DOCX:
                p.alignment = _ALIGN_TO_DOCX[para_align_name]
            _add_formatted_runs(p, item_text, font_name, size_pt, use_omml=use_omml)
        elif _is_numbered_line(stripped):
            indent_spaces = len(raw_line) - len(raw_line.lstrip(" "))
            item_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
            start_num = int(item_match.group(1)) if item_match else 1
            item_text = item_match.group(2) if item_match else re.sub(r"^\d+\.\s+", "", stripped)
            if active_ol_num_id is None:
                # Chỉ dùng số bắt đầu > 1 nếu danh sách mới chủ ý nối tiếp (vd: "4. ...")
                active_ol_num_id = _create_decimal_list_num_id(doc, start_at=start_num if start_num > 1 else 1)
            p = doc.add_paragraph(style="List Number")
            _attach_list_num_pr(p, active_ol_num_id, ilvl=0)
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(4)
            if indent_spaces >= 2:
                p.paragraph_format.left_indent = Cm(1.35)
            if para_align_name in _ALIGN_TO_DOCX:
                p.alignment = _ALIGN_TO_DOCX[para_align_name]
            _add_formatted_runs(p, item_text, font_name, size_pt, use_omml=use_omml)
        else:
            p = doc.add_paragraph()
            if para_align_name in _ALIGN_TO_DOCX:
                p.alignment = _ALIGN_TO_DOCX[para_align_name]
            _add_formatted_runs(p, stripped, font_name, size_pt, use_omml=use_omml)

        i += 1

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _inline_md_to_html(text: str) -> str:
    """Chuyển inline Markdown sang HTML an toàn (escape HTML trước)."""
    safe = html.escape(text or "")

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("***") and tok.endswith("***") and len(tok) > 6:
            return f"<strong><em>{tok[3:-3]}</em></strong>"
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            return f"<strong>{tok[2:-2]}</strong>"
        if tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            return f"<em>{tok[1:-1]}</em>"
        if tok.lower().startswith("&lt;u&gt;") and tok.lower().endswith("&lt;/u&gt;"):
            return f"<u>{tok[9:-10]}</u>"
        if tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            return f"<code>{tok[1:-1]}</code>"
        if tok.startswith("[") and "](" in tok and tok.endswith(")"):
            lbl, _, url = tok[1:-1].partition("](")
            safe_url = url if url.startswith(("http://", "https://", "#")) else "#"
            return f'<a href="{safe_url}" target="_blank" rel="noopener">{lbl}</a>'
        return tok

    # Xử lý <u>...</u> đã được html.escape thành &lt;u&gt;...&lt;/u&gt;
    rendered = _INLINE_TOKEN_RE.sub(_repl, safe)
    return re.sub(r"(?i)&lt;u&gt;([\s\S]*?)&lt;/u&gt;", r"<u>\1</u>", rendered)


def markdown_to_preview_html(
    markdown_text: str,
    title: str = "Tài liệu VTUS AI",
    style_preset: str = "classic",
    include_header_footer: bool = True,
    font_family: str | None = None,
    font_size_pt: float | None = None,
) -> str:
    """Render văn bản Markdown thành trang giấy A4 giống Microsoft Word để xem trước."""
    preset, _, font_css, eff_size_pt = _resolve_typography(
        style_preset, font_family=font_family, font_size_pt=font_size_pt
    )
    doc_title, clean_md = extract_word_title_and_body(markdown_text, default_title=title)
    lines = clean_md.splitlines()
    has_heading = any(ln.strip().startswith("#") for ln in lines)

    body_parts: list[str] = []
    if not has_heading and doc_title:
        body_parts.append(f"<h1>{html.escape(doc_title)}</h1>")

    i = 0
    n = len(lines)
    in_ul = False
    in_ol = False

    def _close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            body_parts.append("</ul>")
            in_ul = False
        if in_ol:
            body_parts.append("</ol>")
            in_ol = False

    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()

        if not stripped:
            nxt = _next_non_empty_line(lines, i + 1)
            _, nxt_body = _parse_aligned_line(nxt)
            if in_ol and _is_numbered_line(nxt_body):
                i += 1
                continue
            if in_ul and _is_bullet_line(nxt_body):
                i += 1
                continue
            _close_lists()
            i += 1
            continue

        pv_align, stripped = _parse_aligned_line(stripped)
        align_attr = f' style="text-align:{pv_align};"' if pv_align else ""

        img_m = _MD_IMAGE_RE.match(stripped)
        if img_m:
            _close_lists()
            alt_txt, img_src = img_m.group(1).strip(), img_m.group(2).strip()
            if _is_safe_img_src(img_src):
                safe_alt = html.escape(alt_txt or "Hình ảnh")
                body_parts.append(
                    f'<p{align_attr}><img src="{img_src}" alt="{safe_alt}" '
                    f'style="max-width:100%;height:auto;display:block;margin:8px auto;" /></p>'
                )
            i += 1
            continue

        if stripped.startswith("```"):
            _close_lists()
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(html.escape(lines[i]))
                i += 1
            i += 1
            body_parts.append(f"<pre><code>{chr(10).join(code_lines)}</code></pre>")
            continue

        if _is_table_row(stripped) and i + 1 < n and _is_table_separator(lines[i + 1]):
            _close_lists()
            headers = _split_table_cells(stripped)
            i += 2
            rows_data: list[list[str]] = []
            while i < n and _is_table_row(lines[i]):
                rows_data.append(_split_table_cells(lines[i]))
                i += 1
            th_html = "".join(f"<th>{_inline_md_to_html(h)}</th>" for h in headers)
            trs = []
            for row in rows_data:
                tds = "".join(
                    f"<td>{_inline_md_to_html(row[c] if c < len(row) else '')}</td>"
                    for c in range(len(headers))
                )
                trs.append(f"<tr>{tds}</tr>")
            body_parts.append(f"<table><thead><tr>{th_html}</tr></thead><tbody>{''.join(trs)}</tbody></table>")
            continue

        if re.match(r"^(?:---|___|\*\*\*)\s*$", stripped):
            _close_lists()
            body_parts.append("<hr/>")
            i += 1
            continue

        if stripped.startswith("#### "):
            _close_lists()
            body_parts.append(f"<h4{align_attr}>{_inline_md_to_html(stripped[5:])}</h4>")
        elif stripped.startswith("### "):
            _close_lists()
            body_parts.append(f"<h3{align_attr}>{_inline_md_to_html(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            _close_lists()
            body_parts.append(f"<h2{align_attr}>{_inline_md_to_html(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            _close_lists()
            body_parts.append(f"<h1{align_attr}>{_inline_md_to_html(stripped[2:])}</h1>")
        elif stripped.startswith("> "):
            _close_lists()
            q_lines = [stripped[2:].strip()]
            while i + 1 < n and lines[i + 1].strip().startswith("> "):
                i += 1
                q_lines.append(lines[i].strip()[2:].strip())
            body_parts.append(f"<blockquote{align_attr}>{_inline_md_to_html(' '.join(q_lines))}</blockquote>")
        elif re.match(r"^[-*•]\s+", stripped):
            if in_ol:
                body_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                body_parts.append("<ul>")
                in_ul = True
            item_txt = re.sub(r"^[-*•]\s+", "", stripped)
            body_parts.append(f"<li{align_attr}>{_inline_md_to_html(item_txt)}</li>")
        elif _is_numbered_line(stripped):
            if in_ul:
                body_parts.append("</ul>")
                in_ul = False
            if not in_ol:
                m_start = re.match(r"^(\d+)\.\s+", stripped)
                s_val = int(m_start.group(1)) if m_start else 1
                body_parts.append(f'<ol start="{s_val}">' if s_val > 1 else "<ol>")
                in_ol = True
            item_txt = re.sub(r"^\d+\.\s+", "", stripped)
            body_parts.append(f"<li{align_attr}>{_inline_md_to_html(item_txt)}</li>")
        else:
            _close_lists()
            body_parts.append(f"<p{align_attr}>{_inline_md_to_html(stripped)}</p>")

        i += 1

    _close_lists()
    stats = count_document_stats(clean_md)
    header_html = (
        f'<div class="doc-header"><span>{html.escape(doc_title[:75])}</span><span>A4 · {stats["words"]} từ</span></div>'
        if include_header_footer
        else ""
    )
    footer_html = (
        f'<div class="doc-footer"><span>VTUS AI Word Studio</span><span>Ước tính {stats["est_pages"]} trang</span></div>'
        if include_header_footer
        else ""
    )

    accent = "#" + preset["accent_hex"]
    heading = "#" + preset["heading_hex"]
    base_px = f"{round(eff_size_pt * 1.22, 1)}px"
    lh = preset["line_spacing"]

    return f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: #eaedf2;
    color: #111827;
    font-family: {font_css};
  }}
  .desk {{
    padding: 24px 18px 36px;
    display: flex;
    justify-content: center;
  }}
  .a4-page {{
    width: 100%;
    max-width: 794px;
    min-height: 980px;
    background: #ffffff;
    border: 1px solid #d1d5db;
    box-shadow: 0 8px 28px rgba(15, 23, 42, 0.09);
    border-radius: 4px;
    padding: 52px 60px 56px;
    display: flex;
    flex-direction: column;
  }}
  .doc-header {{
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #64748b;
    border-bottom: 1px solid #e5e7eb;
    padding-bottom: 8px;
    margin-bottom: 20px;
    font-family: 'Inter', 'Segoe UI', sans-serif;
  }}
  .doc-body {{
    flex: 1;
    font-size: {base_px};
    line-height: {lh};
    color: #111827;
    word-break: break-word;
  }}
  .doc-footer {{
    display: flex;
    justify-content: space-between;
    font-size: 11px;
    color: #64748b;
    border-top: 1px solid #e5e7eb;
    padding-top: 8px;
    margin-top: 28px;
    font-family: 'Inter', 'Segoe UI', sans-serif;
  }}
  h1 {{
    font-size: 1.55em;
    color: {accent};
    margin: 0 0 14px;
    padding-bottom: 6px;
    border-bottom: 2px solid {accent}22;
    line-height: 1.25;
  }}
  h2 {{
    font-size: 1.26em;
    color: {heading};
    margin: 20px 0 8px;
    line-height: 1.3;
  }}
  h3 {{
    font-size: 1.1em;
    color: {heading};
    margin: 15px 0 6px;
  }}
  h4 {{
    font-size: 1.0em;
    color: #374151;
    margin: 12px 0 4px;
  }}
  p {{
    margin: 0 0 10px;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 12px;
    padding-left: 24px;
  }}
  li {{
    margin-bottom: 4px;
  }}
  blockquote {{
    margin: 10px 0 14px;
    padding: 8px 14px;
    border-left: 4px solid {accent};
    background: #f8fafc;
    color: #334155;
    border-radius: 0 4px 4px 0;
  }}
  pre {{
    background: #f1f5f9;
    border-left: 3px solid #94a3b8;
    padding: 10px 12px;
    border-radius: 4px;
    overflow-x: auto;
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 12.5px;
    line-height: 1.45;
  }}
  code {{
    font-family: 'JetBrains Mono', Consolas, monospace;
    font-size: 0.88em;
    background: #f1f5f9;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  pre code {{
    background: transparent;
    padding: 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 12px 0 16px;
    font-size: 0.92em;
  }}
  th, td {{
    border: 1px solid #cbd5e1;
    padding: 7px 10px;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #eef2ff;
    color: #1e293b;
    font-weight: 700;
  }}
  hr {{
    border: none;
    border-top: 1px solid #cbd5e1;
    margin: 16px 0;
  }}
  a {{
    color: #2563eb;
    text-decoration: underline;
  }}
  @media (max-width: 640px) {{
    .desk {{ padding: 12px 8px 20px; }}
    .a4-page {{ padding: 28px 22px 32px; }}
  }}
</style>
</head>
<body spellcheck="false">
  <div class="desk">
    <div class="a4-page">
      {header_html}
      <div class="doc-body">
        {"".join(body_parts)}
      </div>
      {footer_html}
    </div>
  </div>
</body>
</html>"""


def markdown_to_body_html(
    markdown_text: str,
    title: str = "Tài liệu VTUS AI",
) -> str:
    """Trả về phần ruột HTML sạch của tài liệu (dùng cho trình soạn thảo A4 trực tiếp)."""
    full = markdown_to_preview_html(
        markdown_text,
        title=title,
        style_preset="classic",
        include_header_footer=False,
    )
    m = re.search(r'<div class="doc-body">\s*([\s\S]*?)\s*</div>\s*</div>\s*</div>\s*</body>', full)
    return m.group(1).strip() if m else f"<p>{html.escape(markdown_text or '')}</p>"


def docx_bytes_to_markdown(raw_bytes: bytes) -> str:
    """Đọc file .docx được tải lên và chuyển về Markdown sạch để xem & chỉnh sửa."""
    doc = Document(io.BytesIO(raw_bytes))
    lines: list[str] = []
    ol_counter = 0
    for block in doc.element.body:
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            for p in doc.paragraphs:
                if p._p is block:
                    txt = (p.text or "").strip()
                    if not txt:
                        break
                    style_name = (p.style.name if p.style else "") or ""
                    if "Number" in style_name:
                        ol_counter += 1
                        lines.append(f"{ol_counter}. {txt}")
                    else:
                        ol_counter = 0
                        if style_name.startswith("Heading 1"):
                            lines.append(f"# {txt}")
                        elif style_name.startswith("Heading 2"):
                            lines.append(f"## {txt}")
                        elif style_name.startswith("Heading 3"):
                            lines.append(f"### {txt}")
                        elif "Bullet" in style_name:
                            lines.append(f"- {txt}")
                        else:
                            lines.append(txt)
                    lines.append("")
                    break
        elif tag == "tbl":
            ol_counter = 0
            for tbl in doc.tables:
                if tbl._tbl is block and tbl.rows:
                    hdr = [(c.text or "").strip().replace("\n", " ") for c in tbl.rows[0].cells]
                    lines.append("| " + " | ".join(hdr) + " |")
                    lines.append("| " + " | ".join("---" for _ in hdr) + " |")
                    for row in tbl.rows[1:]:
                        vals = [(c.text or "").strip().replace("\n", " ") for c in row.cells]
                        lines.append("| " + " | ".join(vals) + " |")
                    lines.append("")
                    break
    return "\n".join(lines).strip()
