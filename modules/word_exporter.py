from __future__ import annotations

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
    markdown_text: str, default_title: str = "Tài liệu VTUS AI"
) -> tuple[str, str]:
    """Tách tiêu đề chính và chuẩn hóa nội dung Markdown cho tài liệu Word."""
    raw = (markdown_text or "").strip()
    try:
        from modules.output_formatter import normalize_markdown_output

        raw = normalize_markdown_output(raw)
    except Exception:
        pass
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
    r"(\*\*\*[^*\n]+?\*\*\*|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*|`[^`\n]+?`|\[[^\]]+?\]\([^)]+?\))"
)


def _add_formatted_runs(p: Any, text: str, font_name: str = "Times New Roman", base_size_pt: float = 13) -> None:
    """Chuyển các định dạng inline (***bold italic***, **bold**, *italic*, `code`, [text](url)) sang run."""
    pos = 0
    for m in _INLINE_TOKEN_RE.finditer(text or ""):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            r.font.name = font_name
        tok = m.group(0)
        if tok.startswith("***") and tok.endswith("***") and len(tok) > 6:
            r = p.add_run(tok[3:-3])
            r.bold = True
            r.italic = True
            r.font.name = font_name
        elif tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = p.add_run(tok[2:-2])
            r.bold = True
            r.font.name = font_name
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            r = p.add_run(tok[1:-1])
            r.italic = True
            r.font.name = font_name
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = p.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(9.5, base_size_pt - 1.5))
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        elif tok.startswith("[") and "](" in tok and tok.endswith(")"):
            lbl, _, url = tok[1:-1].partition("](")
            r = p.add_run(lbl)
            r.font.name = font_name
            r.font.color.rgb = RGBColor(0x25, 0x63, 0xEB)
            r.underline = True
            if url and not url.startswith("#"):
                r_url = p.add_run(f" ({url})")
                r_url.font.name = font_name
                r_url.font.size = Pt(max(9.0, base_size_pt - 2))
                r_url.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        pos = m.end()

    if pos < len(text or ""):
        r = p.add_run((text or "")[pos:])
        r.font.name = font_name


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


def markdown_to_docx_bytes(
    markdown_text: str,
    default_title: str = "Tài liệu VTUS AI",
    style_preset: str = "classic",
    include_header_footer: bool = True,
) -> bytes:
    """Chuyển văn bản Markdown sang file Word (.docx) chuẩn A4, hỗ trợ bảng, blockquote, code, list."""
    preset = WORD_STYLE_PRESETS.get(style_preset, WORD_STYLE_PRESETS["classic"])
    font_name = preset["docx_font"]
    size_pt = float(preset["size_pt"])
    line_spacing = float(preset["line_spacing"])
    accent_rgb = _hex_to_rgb(preset["accent_hex"])
    heading_rgb = _hex_to_rgb(preset["heading_hex"])

    title, clean_md = extract_word_title_and_body(markdown_text, default_title=default_title)
    doc = Document()

    # Cài khổ giấy A4 & lề tiêu chuẩn
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.5)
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
    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()

        if not stripped:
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
                        _add_formatted_runs(p_cell, txt, font_name, size_pt - 1)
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
            doc.add_heading(_strip_markdown_inline(stripped[5:]), level=4)
        elif stripped.startswith("### "):
            doc.add_heading(_strip_markdown_inline(stripped[4:]), level=3)
        elif stripped.startswith("## "):
            doc.add_heading(_strip_markdown_inline(stripped[3:]), level=2)
        elif stripped.startswith("# "):
            doc.add_heading(_strip_markdown_inline(stripped[2:]), level=1)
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
            _add_formatted_runs(p, " ".join(quote_lines), font_name, size_pt)
        elif re.match(r"^[-*•]\s+", stripped):
            indent_spaces = len(raw_line) - len(raw_line.lstrip(" "))
            item_text = re.sub(r"^[-*•]\s+", "", stripped)
            p = doc.add_paragraph(style="List Bullet")
            if indent_spaces >= 2:
                p.paragraph_format.left_indent = Cm(1.2)
            _add_formatted_runs(p, item_text, font_name, size_pt)
        elif re.match(r"^\d+\.\s+", stripped):
            indent_spaces = len(raw_line) - len(raw_line.lstrip(" "))
            item_text = re.sub(r"^\d+\.\s+", "", stripped)
            p = doc.add_paragraph(style="List Number")
            if indent_spaces >= 2:
                p.paragraph_format.left_indent = Cm(1.2)
            _add_formatted_runs(p, item_text, font_name, size_pt)
        else:
            p = doc.add_paragraph()
            _add_formatted_runs(p, stripped, font_name, size_pt)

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
        if tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            return f"<code>{tok[1:-1]}</code>"
        if tok.startswith("[") and "](" in tok and tok.endswith(")"):
            lbl, _, url = tok[1:-1].partition("](")
            safe_url = url if url.startswith(("http://", "https://", "#")) else "#"
            return f'<a href="{safe_url}" target="_blank" rel="noopener">{lbl}</a>'
        return tok

    return _INLINE_TOKEN_RE.sub(_repl, safe)


def markdown_to_preview_html(
    markdown_text: str,
    title: str = "Tài liệu VTUS AI",
    style_preset: str = "classic",
    include_header_footer: bool = True,
) -> str:
    """Render văn bản Markdown thành trang giấy A4 giống Microsoft Word để xem trước."""
    preset = WORD_STYLE_PRESETS.get(style_preset, WORD_STYLE_PRESETS["classic"])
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
            _close_lists()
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
            body_parts.append(f"<h4>{_inline_md_to_html(stripped[5:])}</h4>")
        elif stripped.startswith("### "):
            _close_lists()
            body_parts.append(f"<h3>{_inline_md_to_html(stripped[4:])}</h3>")
        elif stripped.startswith("## "):
            _close_lists()
            body_parts.append(f"<h2>{_inline_md_to_html(stripped[3:])}</h2>")
        elif stripped.startswith("# "):
            _close_lists()
            body_parts.append(f"<h1>{_inline_md_to_html(stripped[2:])}</h1>")
        elif stripped.startswith("> "):
            _close_lists()
            q_lines = [stripped[2:].strip()]
            while i + 1 < n and lines[i + 1].strip().startswith("> "):
                i += 1
                q_lines.append(lines[i].strip()[2:].strip())
            body_parts.append(f"<blockquote>{_inline_md_to_html(' '.join(q_lines))}</blockquote>")
        elif re.match(r"^[-*•]\s+", stripped):
            if in_ol:
                body_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                body_parts.append("<ul>")
                in_ul = True
            item_txt = re.sub(r"^[-*•]\s+", "", stripped)
            body_parts.append(f"<li>{_inline_md_to_html(item_txt)}</li>")
        elif re.match(r"^\d+\.\s+", stripped):
            if in_ul:
                body_parts.append("</ul>")
                in_ul = False
            if not in_ol:
                body_parts.append("<ol>")
                in_ol = True
            item_txt = re.sub(r"^\d+\.\s+", "", stripped)
            body_parts.append(f"<li>{_inline_md_to_html(item_txt)}</li>")
        else:
            _close_lists()
            body_parts.append(f"<p>{_inline_md_to_html(stripped)}</p>")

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
    font_css = preset["css_font"]
    base_px = "15.5px" if preset["size_pt"] >= 13 else "14.5px"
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
    padding: 18px 14px 28px;
    display: flex;
    justify-content: center;
  }}
  .a4-page {{
    width: 100%;
    max-width: 794px;
    min-height: 920px;
    background: #ffffff;
    border: 1px solid #d1d5db;
    box-shadow: 0 8px 28px rgba(15, 23, 42, 0.09);
    border-radius: 4px;
    padding: 38px 48px 44px;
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
    .a4-page {{ padding: 22px 18px; }}
  }}
</style>
</head>
<body>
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


def docx_bytes_to_markdown(raw_bytes: bytes) -> str:
    """Đọc file .docx được tải lên và chuyển về Markdown sạch để xem & chỉnh sửa."""
    doc = Document(io.BytesIO(raw_bytes))
    lines: list[str] = []
    for block in doc.element.body:
        tag = block.tag.rsplit("}", 1)[-1]
        if tag == "p":
            for p in doc.paragraphs:
                if p._p is block:
                    txt = (p.text or "").strip()
                    if not txt:
                        break
                    style_name = (p.style.name if p.style else "") or ""
                    if style_name.startswith("Heading 1"):
                        lines.append(f"# {txt}")
                    elif style_name.startswith("Heading 2"):
                        lines.append(f"## {txt}")
                    elif style_name.startswith("Heading 3"):
                        lines.append(f"### {txt}")
                    elif "Bullet" in style_name:
                        lines.append(f"- {txt}")
                    elif "Number" in style_name:
                        lines.append(f"1. {txt}")
                    else:
                        lines.append(txt)
                    lines.append("")
                    break
        elif tag == "tbl":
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
