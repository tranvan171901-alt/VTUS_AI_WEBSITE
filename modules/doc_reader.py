from __future__ import annotations

"""
modules/doc_reader.py
Trình trích xuất nội dung đa định dạng (PDF, DOCX, PPTX, CSV, XLSX, TXT)
có giữ vị trí trang / slide / sheet để phục vụ trích dẫn RAG chính xác.
"""

import csv
from io import BytesIO, StringIO
from pathlib import Path
import re
from typing import Any
import xml.etree.ElementTree as ET
import zipfile


def _read_uploaded_bytes(uploaded_file: Any) -> tuple[str, bytes]:
    name = str(getattr(uploaded_file, "name", "") or "document.txt")
    if hasattr(uploaded_file, "getvalue"):
        raw = bytes(uploaded_file.getvalue() or b"")
    elif hasattr(uploaded_file, "read"):
        raw = bytes(uploaded_file.read() or b"")
        if hasattr(uploaded_file, "seek"):
            try:
                uploaded_file.seek(0)
            except Exception:  # noqa: BLE001
                pass
    elif isinstance(uploaded_file, (str, Path)):
        p = Path(uploaded_file)
        name = p.name
        raw = p.read_bytes() if p.exists() else b""
    else:
        raw = b""
    return name, raw


def _decode_text_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_pdf_sections(raw: bytes) -> list[dict[str, str]]:
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name, fromlist=["PdfReader"])
            reader = mod.PdfReader(BytesIO(raw))
            sections: list[dict[str, str]] = []
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    sections.append({"location": f"Trang {idx}", "text": txt})
            if sections:
                return sections
        except Exception:  # noqa: BLE001
            continue
    return []


def _extract_pdf(raw: bytes) -> str:
    sections = _extract_pdf_sections(raw)
    return "\n\n".join(f"[{s['location']}]\n{s['text']}" for s in sections).strip()


def _extract_docx_sections(raw: bytes) -> list[dict[str, str]]:
    try:
        from docx import Document

        doc = Document(BytesIO(raw))
        sections: list[dict[str, str]] = []
        current_loc = "Phần đầu"
        buf: list[str] = []

        def _flush() -> None:
            if buf:
                sections.append({"location": current_loc, "text": "\n".join(buf).strip()})
                buf.clear()

        for p in doc.paragraphs:
            t = (p.text or "").strip()
            if not t:
                continue
            style_name = (p.style.name if p.style else "") or ""
            if style_name.startswith("Heading"):
                _flush()
                current_loc = t[:80]
                buf.append(t)
            else:
                buf.append(t)
        _flush()

        for t_idx, tbl in enumerate(doc.tables, start=1):
            rows_txt: list[str] = []
            for row in tbl.rows:
                row_vals = [(c.text or "").strip() for c in row.cells]
                if any(row_vals):
                    rows_txt.append(" | ".join(row_vals))
            if rows_txt:
                sections.append({"location": f"Bảng {t_idx}", "text": "\n".join(rows_txt)})
        return sections
    except Exception:  # noqa: BLE001
        return []


def _extract_docx(raw: bytes) -> str:
    sections = _extract_docx_sections(raw)
    return "\n\n".join(s["text"] for s in sections if s.get("text")).strip()


def _pptx_slide_number(path_str: str) -> int:
    m = re.search(r"(\d+)\.xml$", path_str)
    return int(m.group(1)) if m else 0


def _extract_pptx_sections(raw: bytes) -> list[dict[str, str]]:
    """Trích xuất từng slide PPTX bằng python-pptx (nếu có) hoặc XML zip chuẩn."""
    try:
        from pptx import Presentation  # type: ignore[import-not-found]

        prs = Presentation(BytesIO(raw))
        sections: list[dict[str, str]] = []
        for idx, slide in enumerate(prs.slides, start=1):
            parts: list[str] = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text_frame:
                    txt = (shape.text_frame.text or "").strip()
                    if txt:
                        parts.append(txt)
                if getattr(shape, "has_table", False) and shape.table:
                    for row in shape.table.rows:
                        vals = [(c.text or "").strip() for c in row.cells]
                        if any(vals):
                            parts.append(" | ".join(vals))
            if getattr(slide, "has_notes_slide", False) and slide.notes_slide:
                notes = (slide.notes_slide.notes_text_frame.text or "").strip()
                if notes:
                    parts.append(f"[Ghi chú diễn giả] {notes}")
            if parts:
                sections.append({"location": f"Slide {idx}", "text": "\n".join(parts)})
        return sections
    except Exception:  # noqa: BLE001
        pass

    # Fallback pure-Python đọc trực tiếp XML bên trong .pptx (ZIP archive)
    try:
        sections = []
        with zipfile.ZipFile(BytesIO(raw)) as zf:
            slide_files = sorted(
                (n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)),
                key=_pptx_slide_number,
            )
            for s_path in slide_files:
                s_num = _pptx_slide_number(s_path)
                xml_bytes = zf.read(s_path)
                root = ET.fromstring(xml_bytes)
                texts: list[str] = []
                for p_elem in root.iter():
                    if p_elem.tag.endswith("}p"):
                        runs = [
                            t_elem.text
                            for t_elem in p_elem.iter()
                            if t_elem.tag.endswith("}t") and t_elem.text
                        ]
                        line = "".join(runs).strip()
                        if line:
                            texts.append(line)
                notes_path = f"ppt/notesSlides/notesSlide{s_num}.xml"
                if notes_path in zf.namelist():
                    n_root = ET.fromstring(zf.read(notes_path))
                    n_runs = [
                        el.text.strip()
                        for el in n_root.iter()
                        if el.tag.endswith("}t") and el.text and el.text.strip()
                    ]
                    # Bỏ số trang slide trùng lặp nếu chỉ có số
                    notes_txt = " ".join(x for x in n_runs if not x.isdigit()).strip()
                    if notes_txt:
                        texts.append(f"[Ghi chú diễn giả] {notes_txt}")
                if texts:
                    sections.append({"location": f"Slide {s_num}", "text": "\n".join(texts)})
        return sections
    except Exception:  # noqa: BLE001
        return []


def _extract_pptx(raw: bytes) -> str:
    sections = _extract_pptx_sections(raw)
    return "\n\n".join(f"[{s['location']}]\n{s['text']}" for s in sections).strip()


def _extract_csv_sections(raw: bytes) -> list[dict[str, str]]:
    text = _decode_text_bytes(raw)
    reader = csv.reader(StringIO(text))
    rows: list[str] = []
    for row in reader:
        if any((c or "").strip() for c in row):
            rows.append(" | ".join((c or "").strip() for c in row))
    if not rows:
        return []
    sections: list[dict[str, str]] = []
    block = 40
    for start in range(0, len(rows), block):
        end = min(len(rows), start + block)
        sections.append({"location": f"Dòng {start + 1}-{end}", "text": "\n".join(rows[start:end])})
    return sections


def _extract_csv(raw: bytes) -> str:
    sections = _extract_csv_sections(raw)
    return "\n".join(s["text"] for s in sections).strip()


def _extract_xlsx_sections(raw: bytes) -> list[dict[str, str]]:
    try:
        from openpyxl import load_workbook  # type: ignore[import-not-found]

        wb = load_workbook(BytesIO(raw), data_only=True)
        sections: list[dict[str, str]] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            lines: list[str] = []
            for row in ws.iter_rows(values_only=True):
                vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if vals:
                    lines.append(" | ".join(vals))
            if lines:
                sections.append({"location": f"Sheet: {sheet_name}", "text": "\n".join(lines)})
        return sections
    except Exception:  # noqa: BLE001
        return []


def _extract_xlsx(raw: bytes) -> str:
    sections = _extract_xlsx_sections(raw)
    return "\n\n".join(f"--- {s['location']} ---\n{s['text']}" for s in sections).strip()


def _extract_text_sections(raw: bytes) -> list[dict[str, str]]:
    text = _decode_text_bytes(raw).strip()
    if not text:
        return []
    lines = text.splitlines()
    if len(lines) <= 45:
        return [{"location": "Toàn văn", "text": text}]
    sections: list[dict[str, str]] = []
    step = 40
    for start in range(0, len(lines), step):
        end = min(len(lines), start + step)
        chunk = "\n".join(lines[start:end]).strip()
        if chunk:
            sections.append({"location": f"Dòng {start + 1}-{end}", "text": chunk})
    return sections


def extract_structured_sections(uploaded_file: Any, max_chars: int = 60000) -> dict[str, Any]:
    """Trả về nội dung + danh sách các đoạn kèm vị trí (Trang/Slide/Sheet/Dòng)."""
    name, raw = _read_uploaded_bytes(uploaded_file)
    if not raw:
        return {
            "ok": False,
            "name": name,
            "ext": Path(name).suffix.lower(),
            "text": "",
            "sections": [],
            "error": f"Tệp '{name}' rỗng hoặc không đọc được dữ liệu.",
        }

    ext = Path(name).suffix.lower()
    sections: list[dict[str, str]] = []
    if ext == ".pdf":
        sections = _extract_pdf_sections(raw)
        if not sections:
            return {
                "ok": False,
                "name": name,
                "ext": ext,
                "text": "",
                "sections": [],
                "error": f"Không trích xuất được chữ từ '{name}' (có thể là PDF scan/hình ảnh).",
            }
        text = "\n\n".join(f"[{s['location']}]\n{s['text']}" for s in sections)
    elif ext == ".docx":
        sections = _extract_docx_sections(raw)
        if not sections:
            return {
                "ok": False,
                "name": name,
                "ext": ext,
                "text": "",
                "sections": [],
                "error": f"Không đọc được nội dung Word từ '{name}'.",
            }
        text = "\n\n".join(s["text"] for s in sections)
    elif ext == ".doc":
        sections = _extract_docx_sections(raw)
        if not sections:
            return {
                "ok": False,
                "name": name,
                "ext": ext,
                "text": "",
                "sections": [],
                "error": f"Định dạng .doc cũ chưa được hỗ trợ trực tiếp; vui lòng chuyển '{name}' sang .docx.",
            }
        text = "\n\n".join(s["text"] for s in sections)
    elif ext == ".pptx":
        sections = _extract_pptx_sections(raw)
        if not sections:
            return {
                "ok": False,
                "name": name,
                "ext": ext,
                "text": "",
                "sections": [],
                "error": f"Không đọc được nội dung PowerPoint từ '{name}'.",
            }
        text = "\n\n".join(f"[{s['location']}]\n{s['text']}" for s in sections)
    elif ext == ".csv":
        sections = _extract_csv_sections(raw)
        text = "\n".join(s["text"] for s in sections)
    elif ext == ".xlsx":
        sections = _extract_xlsx_sections(raw)
        if not sections:
            return {
                "ok": False,
                "name": name,
                "ext": ext,
                "text": "",
                "sections": [],
                "error": f"Không đọc được bảng tính Excel từ '{name}'.",
            }
        text = "\n\n".join(f"--- {s['location']} ---\n{s['text']}" for s in sections)
    elif ext == ".xls":
        sections = _extract_xlsx_sections(raw)
        if not sections:
            return {
                "ok": False,
                "name": name,
                "ext": ext,
                "text": "",
                "sections": [],
                "error": f"Định dạng .xls nhị phân cũ chưa được hỗ trợ trực tiếp; vui lòng lưu '{name}' sang .xlsx.",
            }
        text = "\n\n".join(f"--- {s['location']} ---\n{s['text']}" for s in sections)
    else:
        sections = _extract_text_sections(raw)
        text = "\n".join(s["text"] for s in sections).strip()

    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars] + "\n\n[...Đã cắt bớt do vượt giới hạn ký tự...]"

    return {"ok": True, "name": name, "ext": ext, "text": text, "sections": sections, "error": None}


def extract_text_from_uploaded_file(uploaded_file: Any, max_chars: int = 60000) -> dict[str, Any]:
    res = extract_structured_sections(uploaded_file, max_chars=max_chars)
    return {"ok": res["ok"], "text": res["text"], "error": res["error"]}
