from __future__ import annotations

import base64
from io import BytesIO
import re
from typing import Any

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

try:
    import mammoth  # type: ignore[import-not-found]
    HAS_MAMMOTH = True
except Exception:  # noqa: BLE001
    mammoth = None  # type: ignore[assignment]
    HAS_MAMMOTH = False

_WORD_CREATE_RE = re.compile(
    r"\b(word|docx|\.docx|tài\s*liệu\s*word|file\s*word|bản\s*word|văn\s*bản\s*word"
    r"|báo\s*cáo\s*word|đơn\s*xin|hợp\s*đồng|giáo\s*án|luận\s*văn|biên\s*bản)\b"
    r"|(?:tạo|xuất|làm|soạn|viết|lập|kết\s*xuất)\s+(?:giúp|cho)?\s*(?:mình|tôi)?\s*(?:một\s+)?(?:file|tài\s*liệu|bản)?\s*(?:word|docx)",
    re.IGNORECASE,
)

_WORD_EDIT_RE = re.compile(
    r"\b(sửa|chỉnh\s*sửa|cập\s*nhật|bổ\s*sung|thêm\s*(?:mục|bảng|phần|đoạn|nội\s*dung)|"
    r"xóa\s*(?:mục|phần|đoạn)|viết\s*lại|đổi\s*(?:tên|tiêu\s*đề|nội\s*dung)|hoàn\s*thiện)\b"
    r".{0,45}\b(word|docx|tài\s*liệu|bản\s*này|file\s*này|báo\s*cáo|nội\s*dung\s*trên)\b",
    re.IGNORECASE,
)

_IMAGE_MD_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def wants_word_file(prompt: str, has_active_doc: bool = False) -> bool:
    q = (prompt or "").strip()
    if not q:
        return False
    if _WORD_CREATE_RE.search(q):
        return True
    if has_active_doc and _WORD_EDIT_RE.search(q):
        return True
    return False


def is_word_edit_request(prompt: str) -> bool:
    return bool(_WORD_EDIT_RE.search((prompt or "").strip()))


def extract_doc_title(markdown_text: str) -> str:
    for raw in (markdown_text or "").splitlines():
        cleaned = re.sub(r"^#+\s*", "", raw).strip()
        cleaned = re.sub(r"[*_`>\[\]]+", "", cleaned).strip()
        if cleaned:
            return cleaned[:80]
    return "Tai_lieu_VTUS_AI"


def make_docx_filename(title: str) -> str:
    ascii_slug = re.sub(r"[^A-Za-z0-9]+", "_", title or "").strip("_")
    return f"{ascii_slug[:45] or 'VTUS_AI_Document'}.docx"


def _add_page_number_to_run(run) -> None:
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _add_numpages_to_run(run) -> None:
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "NUMPAGES"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def _set_cell_shading(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color.lstrip("#"))
    tcPr.append(shd)


def _add_formatted_runs(paragraph, text: str, font_size: float = 11.0, base_color: RGBColor | None = None) -> None:
    # Tách bold (**...**), italic (*...*), code (`...`) gọn gàng
    token_re = re.compile(r"(\*\*[^*]+\*\*|\*[^*\n]+\*|`[^`\n]+`)")
    pos = 0
    for match in token_re.finditer(text or ""):
        if match.start() > pos:
            plain = text[pos : match.start()]
            r = paragraph.add_run(plain)
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            if base_color:
                r.font.color.rgb = base_color
        tok = match.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2])
            r.bold = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            if base_color:
                r.font.color.rgb = base_color
        elif tok.startswith("*") and tok.endswith("*"):
            r = paragraph.add_run(tok[1:-1])
            r.italic = True
            r.font.name = "Times New Roman"
            r.font.size = Pt(font_size)
            if base_color:
                r.font.color.rgb = base_color
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(9.5, font_size - 1.0))
            r.font.color.rgb = RGBColor(0x1E, 0x3A, 0x8A)
        pos = match.end()

    if pos < len(text or ""):
        tail = text[pos:]
        r = paragraph.add_run(tail)
        r.font.name = "Times New Roman"
        r.font.size = Pt(font_size)
        if base_color:
            r.font.color.rgb = base_color


def _try_insert_image(doc: Document, src: str, alt_text: str) -> bool:
    clean_src = (src or "").strip()
    if clean_src.startswith("data:image/"):
        try:
            _, b64_part = clean_src.split(",", 1)
            img_bytes = base64.b64decode(b64_part)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run()
            run.add_picture(BytesIO(img_bytes), width=Inches(4.8))
            if alt_text:
                cap = doc.add_paragraph()
                cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                crun = cap.add_run(alt_text)
                crun.italic = True
                crun.font.size = Pt(9.5)
                crun.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
            return True
        except Exception:  # noqa: BLE001
            return False
    return False


def markdown_to_docx_bytes(markdown_text: str, doc_title: str | None = None) -> bytes:
    doc = Document()

    # Cấu hình khổ giấy A4 chuẩn và căn lề
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.0)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(12)
    normal_style.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal_style.paragraph_format.line_spacing = 1.25
    normal_style.paragraph_format.space_after = Pt(6)

    # Header & Footer kèm số trang
    if doc_title:
        hdr = section.header.paragraphs[0]
        hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hdr.add_run(doc_title[:80])
        hrun.font.name = "Times New Roman"
        hrun.font.size = Pt(9.5)
        hrun.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    ftr = section.footer.paragraphs[0]
    ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
    frun1 = ftr.add_run("Trang ")
    frun1.font.name = "Times New Roman"
    frun1.font.size = Pt(9.5)
    frun1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    _add_page_number_to_run(ftr.add_run())
    frun2 = ftr.add_run(" / ")
    frun2.font.name = "Times New Roman"
    frun2.font.size = Pt(9.5)
    frun2.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
    _add_numpages_to_run(ftr.add_run())

    lines = (markdown_text or "").splitlines()
    table_buffer: list[list[str]] = []

    def _flush_table() -> None:
        nonlocal table_buffer
        if not table_buffer:
            return
        max_cols = max(len(r) for r in table_buffer)
        tbl = doc.add_table(rows=len(table_buffer), cols=max_cols)
        tbl.style = "Table Grid"
        for r_idx, row_cells in enumerate(table_buffer):
            for c_idx in range(max_cols):
                val = row_cells[c_idx] if c_idx < len(row_cells) else ""
                cell = tbl.cell(r_idx, c_idx)
                p = cell.paragraphs[0]
                p.paragraph_format.space_before = Pt(2)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.15
                if r_idx == 0:
                    _set_cell_shading(cell, "E2E8F0")
                    _add_formatted_runs(p, val, font_size=10.5, base_color=RGBColor(0x0F, 0x17, 0x2A))
                    for run in p.runs:
                        run.bold = True
                else:
                    _add_formatted_runs(p, val, font_size=10.5, base_color=RGBColor(0x1E, 0x29, 0x3B))
        doc.add_paragraph("")
        table_buffer = []

    for raw in lines:
        line = raw.strip()
        if not line:
            _flush_table()
            continue

        if line.startswith("|") and line.endswith("|"):
            inner = line[1:-1].strip()
            cells = [c.strip() for c in inner.split("|")]
            if all(re.fullmatch(r"[:\-\s]+", c or "") for c in cells):
                continue
            table_buffer.append(cells)
            continue

        _flush_table()

        img_match = _IMAGE_MD_RE.fullmatch(line)
        if img_match:
            alt_txt, src_url = img_match.group(1).strip(), img_match.group(2).strip()
            if _try_insert_image(doc, src_url, alt_txt):
                continue
            p_img_note = doc.add_paragraph()
            p_img_note.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r_img = p_img_note.add_run(f"[Hình ảnh: {alt_txt or src_url}]")
            r_img.italic = True
            r_img.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
            continue

        if line.startswith("### "):
            p = doc.add_heading(level=3)
            _add_formatted_runs(p, line[4:].strip(), font_size=12.5, base_color=RGBColor(0x1E, 0x29, 0x3B))
        elif line.startswith("## "):
            p = doc.add_heading(level=2)
            _add_formatted_runs(p, line[3:].strip(), font_size=13.5, base_color=RGBColor(0x1E, 0x3A, 0x8A))
        elif line.startswith("# "):
            p = doc.add_heading(level=1)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            _add_formatted_runs(p, line[2:].strip(), font_size=15.5, base_color=RGBColor(0x0F, 0x17, 0x2A))
        elif re.match(r"^[-*•]\s+", line):
            item_txt = re.sub(r"^[-*•]\s+", "", line)
            p = doc.add_paragraph(style="List Bullet")
            _add_formatted_runs(p, item_txt, font_size=11.5)
        elif re.match(r"^\d+\.\s+", line):
            item_txt = re.sub(r"^\d+\.\s+", "", line)
            p = doc.add_paragraph(style="List Number")
            _add_formatted_runs(p, item_txt, font_size=11.5)
        elif line == "---":
            p = doc.add_paragraph("________________________________________")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)
        else:
            p = doc.add_paragraph()
            _add_formatted_runs(p, line, font_size=12.0)

    _flush_table()

    buf = BytesIO()
    doc.save(buf)
    return buf.getvalue()


def docx_bytes_to_preview_html(docx_bytes: bytes) -> dict[str, Any]:
    """Chuyển DOCX bytes sang HTML thực tế qua mammoth để dựng trang A4 xem trước."""
    if not docx_bytes:
        return {"html": "<p>Chưa có dữ liệu tài liệu.</p>", "engine": "empty"}

    if HAS_MAMMOTH and mammoth is not None:
        try:
            with BytesIO(docx_bytes) as bio:
                result = mammoth.convert_to_html(bio)
                raw_html = (result.value or "").strip()
                if raw_html:
                    return {"html": raw_html, "engine": "mammoth"}
        except Exception:  # noqa: BLE001
            pass

    # Fallback đọc đoạn văn bản trực tiếp từ docx_bytes nếu mammoth chưa khả dụng
    doc = Document(BytesIO(docx_bytes))
    parts: list[str] = []
    for p in doc.paragraphs:
        t = (p.text or "").strip()
        if not t:
            continue
        style_name = (p.style.name or "").lower() if p.style else ""
        if "heading 1" in style_name:
            parts.append(f"<h1>{t}</h1>")
        elif "heading 2" in style_name:
            parts.append(f"<h2>{t}</h2>")
        elif "heading 3" in style_name:
            parts.append(f"<h3>{t}</h3>")
        else:
            parts.append(f"<p>{t}</p>")

    for tbl in doc.tables:
        t_rows = []
        for r_i, row in enumerate(tbl.rows):
            tag = "th" if r_i == 0 else "td"
            cells_html = "".join(f"<{tag}>{(c.text or '').strip()}</{tag}>" for c in row.cells)
            t_rows.append(f"<tr>{cells_html}</tr>")
        parts.append(f"<table>{''.join(t_rows)}</table>")

    return {"html": "\n".join(parts) or "<p>Tài liệu trống.</p>", "engine": "docx-fallback"}
