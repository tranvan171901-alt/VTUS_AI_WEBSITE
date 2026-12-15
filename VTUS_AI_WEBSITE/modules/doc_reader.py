from __future__ import annotations

import csv
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any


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


def _extract_pdf(raw: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
        reader = PdfReader(BytesIO(raw))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Trang {idx}]\n{txt}")
        return "\n\n".join(pages).strip()
    except Exception:  # noqa: BLE001
        pass

    try:
        from PyPDF2 import PdfReader  # type: ignore[import-not-found]
        reader = PdfReader(BytesIO(raw))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if txt:
                pages.append(f"[Trang {idx}]\n{txt}")
        return "\n\n".join(pages).strip()
    except Exception:  # noqa: BLE001
        return ""


def _extract_docx(raw: bytes) -> str:
    try:
        from docx import Document
        doc = Document(BytesIO(raw))
        lines: list[str] = []
        for p in doc.paragraphs:
            t = (p.text or "").strip()
            if t:
                lines.append(t)
        for tbl in doc.tables:
            for row in tbl.rows:
                row_vals = [(c.text or "").strip() for c in row.cells]
                if any(row_vals):
                    lines.append(" | ".join(row_vals))
        return "\n".join(lines).strip()
    except Exception:  # noqa: BLE001
        return ""


def _extract_csv(raw: bytes) -> str:
    text = _decode_text_bytes(raw)
    reader = csv.reader(StringIO(text))
    rows: list[str] = []
    for row in reader:
        if any((c or "").strip() for c in row):
            rows.append(" | ".join((c or "").strip() for c in row))
    return "\n".join(rows).strip()


def _extract_xlsx(raw: bytes) -> str:
    try:
        from openpyxl import load_workbook  # type: ignore[import-not-found]
        wb = load_workbook(BytesIO(raw), data_only=True)
        out: list[str] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            out.append(f"--- Sheet: {sheet_name} ---")
            for row in ws.iter_rows(values_only=True):
                vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if vals:
                    out.append(" | ".join(vals))
        return "\n".join(out).strip()
    except Exception:  # noqa: BLE001
        return ""


def extract_text_from_uploaded_file(uploaded_file: Any, max_chars: int = 60000) -> dict[str, Any]:
    name, raw = _read_uploaded_bytes(uploaded_file)
    if not raw:
        return {"ok": False, "text": "", "error": f"Tệp '{name}' rỗng hoặc không đọc được dữ liệu."}

    ext = Path(name).suffix.lower()
    if ext == ".pdf":
        text = _extract_pdf(raw)
        if not text:
            return {
                "ok": False,
                "text": "",
                "error": f"Không trích xuất được chữ từ '{name}' (có thể là PDF scan/hình ảnh).",
            }
    elif ext in (".docx", ".doc"):
        text = _extract_docx(raw)
        if not text:
            return {"ok": False, "text": "", "error": f"Không đọc được nội dung Word từ '{name}'."}
    elif ext == ".csv":
        text = _extract_csv(raw)
    elif ext in (".xlsx", ".xls"):
        text = _extract_xlsx(raw)
        if not text:
            return {"ok": False, "text": "", "error": f"Không đọc được bảng tính Excel từ '{name}'."}
    else:
        text = _decode_text_bytes(raw).strip()

    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars] + "\n\n[...Đã cắt bớt do vượt giới hạn ký tự...]"

    return {"ok": True, "text": text, "error": None}
