from __future__ import annotations

"""
modules/doc_generator.py
Document Engine mở rộng cho VTUS AI:
- Tạo file Excel (.xlsx) chuyên nghiệp có định dạng header, viền, tự co giãn độ rộng cột
- Tạo file PDF (.pdf) chuẩn A4 hỗ trợ tiếng Việt Unicode qua Pillow
- Tạo file Word (.docx) kế thừa từ modules.word_exporter
- Phân tích bảng dữ liệu (CSV/XLSX) bằng pandas.
"""

import io
from pathlib import Path
import textwrap
from typing import Any, Dict, List, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from modules import doc_reader, word_exporter

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/times.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_BOLD_FONT_CANDIDATES = (
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = _BOLD_FONT_CANDIDATES if bold else _FONT_CANDIDATES
    for p in paths:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def create_excel_bytes(
    sheets: Dict[str, List[List[Any]]],
    *,
    title: str = "VTUS AI Report",
) -> bytes:
    """Tạo file Excel (.xlsx) từ dict {tên_sheet: danh_sách_hàng}."""
    wb = Workbook()
    first = True
    thin = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_fill = PatternFill(start_color="4F46E5", end_color="4F46E5", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=11, color="111827")

    for sheet_name, rows in (sheets or {"Sheet1": [["Thông báo"], ["Không có dữ liệu"]]}).items():
        ws = wb.active if first else wb.create_sheet()
        first = False
        ws.title = (sheet_name or "Sheet1")[:31]
        col_widths: Dict[int, int] = {}

        for r_idx, row in enumerate(rows, start=1):
            for c_idx, val in enumerate(row, start=1):
                cell = ws.cell(row=r_idx, column=c_idx, value=val)
                cell.border = border
                if r_idx == 1:
                    cell.fill = header_fill
                    cell.font = header_font
                    cell.alignment = Alignment(horizontal="center", vertical="center")
                else:
                    cell.font = body_font
                    cell.alignment = Alignment(vertical="top", wrap_text=True)
                s_len = len(str(val or ""))
                col_widths[c_idx] = max(col_widths.get(c_idx, 10), min(48, s_len + 4))

        for c_idx, w in col_widths.items():
            ws.column_dimensions[get_column_letter(c_idx)].width = w
        ws.freeze_panes = "A2"

    wb.properties.title = title
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def create_pdf_bytes(
    markdown_text: str,
    *,
    title: str = "Tài liệu VTUS AI",
) -> bytes:
    """Tạo file PDF nhiều trang chuẩn A4 (150 DPI) hỗ trợ đầy đủ tiếng Việt Unicode."""
    width, height = 1240, 1754  # A4 @ 150 DPI
    margin_x = 95
    margin_top = 95
    margin_bottom = 95
    max_text_px = width - 2 * margin_x

    font_h1 = _load_font(34, bold=True)
    font_h2 = _load_font(26, bold=True)
    font_body = _load_font(21, bold=False)
    font_foot = _load_font(16, bold=False)

    pages: List[Image.Image] = []

    def _new_page() -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
        im = Image.new("RGB", (width, height), "white")
        dr = ImageDraw.Draw(im)
        return im, dr, margin_top

    img, draw, y = _new_page()

    # Tiêu đề trang đầu
    draw.text((margin_x, y), title[:75], fill=(30, 58, 95), font=font_h1)
    y += 50
    draw.line([(margin_x, y), (width - margin_x, y)], fill=(79, 70, 229), width=3)
    y += 28

    clean_lines = (markdown_text or "").splitlines()
    for raw_line in clean_lines:
        stripped = raw_line.strip()
        if not stripped:
            y += 14
            continue

        fnt = font_body
        color = (17, 24, 39)
        extra_gap = 8
        txt = stripped
        if stripped.startswith("# "):
            fnt = font_h1
            color = (30, 58, 95)
            txt = stripped[2:].strip()
            extra_gap = 16
        elif stripped.startswith("## "):
            fnt = font_h2
            color = (30, 27, 75)
            txt = stripped[3:].strip()
            extra_gap = 12
        elif stripped.startswith("### "):
            fnt = font_h2
            color = (55, 65, 81)
            txt = stripped[4:].strip()
            extra_gap = 10

        txt = txt.replace("**", "").replace("`", "")
        avg_char_px = 11 if fnt == font_body else 14
        wrap_chars = max(35, int(max_text_px / avg_char_px))
        wrapped = textwrap.wrap(txt, width=wrap_chars) or [txt]

        for w_line in wrapped:
            bbox = draw.textbbox((0, 0), w_line, font=fnt)
            line_h = (bbox[3] - bbox[1]) + 10
            if y + line_h > height - margin_bottom:
                pages.append(img)
                img, draw, y = _new_page()
            draw.text((margin_x, y), w_line, fill=color, font=fnt)
            y += line_h
        y += extra_gap

    pages.append(img)

    # Thêm số trang ở chân trang
    total_pages = len(pages)
    for p_idx, p_img in enumerate(pages, start=1):
        p_draw = ImageDraw.Draw(p_img)
        footer_txt = f"VTUS AI · Trang {p_idx}/{total_pages}"
        p_draw.text((margin_x, height - 55), footer_txt, fill=(100, 116, 139), font=font_foot)

    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", resolution=150.0, save_all=True, append_images=pages[1:])
    return buf.getvalue()


def create_word_bytes(markdown_text: str, *, title: str = "Tài liệu VTUS AI") -> bytes:
    return word_exporter.markdown_to_docx_bytes(markdown_text, default_title=title)


def create_txt_bytes(text: str, *, title: str = "") -> bytes:
    """Chuyển nội dung sang plain text UTF-8 sạch (bỏ Markdown/HTML/LaTeX lỗi, giữ xuống dòng tự nhiên)."""
    import re as _re

    raw = word_exporter.sanitize_text_for_docx(str(text or "").strip())
    # Bỏ wrapper code fence nếu người dùng muốn plain text trực tiếp từ câu trả lời
    lines_out: List[str] = []
    if title and title.strip() and title.strip().lower() not in ("tài liệu vtus ai", "vtus ai"):
        t_clean = _re.sub(r"\.txt$", "", title.strip(), flags=_re.IGNORECASE).strip()
        if t_clean and not raw.lstrip().startswith(t_clean):
            lines_out.append(t_clean)
            lines_out.append("=" * min(len(t_clean), 60))
            lines_out.append("")

    for ln in raw.splitlines():
        s = ln.rstrip()
        if s.strip().startswith("```"):
            continue
        # Bỏ ký hiệu heading Markdown đầu dòng
        s = _re.sub(r"^\s{0,3}#{1,6}\s+", "", s)
        # Bỏ wrapper căn lề HTML nếu còn
        s = _re.sub(r'(?i)</?p(?:\s+align="(?:left|center|right|justify)")?>', "", s)
        s = _re.sub(r"(?i)</?u>", "", s)
        # Chuyển link Markdown [nhãn](url) -> nhãn (url)
        s = _re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", s)
        # Bỏ dấu đậm/nghiêng/inline code
        s = s.replace("***", "").replace("**", "").replace("`", "")
        s = _re.sub(r"(?<!\*)\*(?!\*)([^*]+)\*(?!\*)", r"\1", s)
        # Dọn blockquote
        s = _re.sub(r"^\s*>\s?", "", s)
        lines_out.append(s)

    final_txt = "\n".join(lines_out)
    final_txt = _re.sub(r"\n{3,}", "\n\n", final_txt).strip()
    return final_txt.encode("utf-8")


def analyze_tabular_file(uploaded_file: Any, max_preview_rows: int = 8) -> Dict[str, Any]:
    """Phân tích nhanh file CSV hoặc XLSX bằng pandas (cột, kiểu dữ liệu, thống kê mô tả)."""
    name, raw = doc_reader._read_uploaded_bytes(uploaded_file)
    if not raw:
        return {"ok": False, "error": f"Tệp '{name}' rỗng."}

    ext = Path(name).suffix.lower()
    try:
        if ext == ".csv":
            df = pd.read_csv(io.BytesIO(raw))
        elif ext in (".xlsx", ".xls"):
            df = pd.read_excel(io.BytesIO(raw))
        else:
            return {"ok": False, "error": f"Chỉ hỗ trợ phân tích CSV/XLSX, nhận '{ext}'."}
    except Exception as exc:
        return {"ok": False, "error": f"Không đọc được bảng dữ liệu '{name}': {exc}"}

    rows, cols = df.shape
    num_cols = list(df.select_dtypes(include="number").columns)
    stats_summary: Dict[str, Dict[str, float]] = {}
    for col in num_cols[:10]:
        ser = df[col].dropna()
        if not ser.empty:
            stats_summary[str(col)] = {
                "min": round(float(ser.min()), 4),
                "max": round(float(ser.max()), 4),
                "mean": round(float(ser.mean()), 4),
                "sum": round(float(ser.sum()), 4),
            }

    preview_csv = df.head(max_preview_rows).to_csv(index=False)
    return {
        "ok": True,
        "filename": name,
        "rows": int(rows),
        "columns": [str(c) for c in df.columns],
        "numeric_stats": stats_summary,
        "preview": preview_csv,
    }
