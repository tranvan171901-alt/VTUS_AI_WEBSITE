import io
import pandas as pd
from pypdf import PdfReader
from docx import Document

_TEXT_EXTS = (
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".json", ".html", ".css", ".sql", ".yaml", ".yml", ".csv",
)


def _clean_and_limit(text: str, max_chars: int = 60000) -> str:
    lines = [line.rstrip() for line in (text or "").splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    limit = max(500, int(max_chars or 60000))
    if len(cleaned) <= limit:
        return cleaned
    cut = cleaned[:limit]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut + "\n...[Đã cắt bớt để giữ tốc độ phản hồi]..."


def _read_csv_smart(raw_bytes: bytes) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "cp1258", "latin1"):
        for sep in (",", ";", "\t"):
            try:
                df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, sep=sep)
                if df.shape[1] >= 1:
                    return df
            except Exception:
                continue
    return pd.read_csv(io.BytesIO(raw_bytes), encoding="utf-8", errors="replace")


def _format_dataframe(df: pd.DataFrame, sheet_label: str = "Dữ liệu") -> str:
    rows, cols = df.shape
    preview_rows = min(rows, 400)
    table_text = df.head(preview_rows).to_csv(index=False)
    parts = [
        f"[{sheet_label}] Kích thước: {rows} dòng x {cols} cột",
        f"Các cột: {list(df.columns)}",
        f"Nội dung ({preview_rows}/{rows} dòng):\n{table_text}",
    ]
    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        parts.append(f"Thống kê số:\n{num_df.describe().to_string()}")
    return "\n".join(parts)


def extract_text_from_uploaded_file(uploaded_file, max_chars: int = 60000) -> dict:
    if uploaded_file is None:
        return {"ok": False, "text": "", "error": "Chưa có tệp nào được chọn."}

    filename = (getattr(uploaded_file, "name", "") or "").lower()
    raw_bytes = bytes(uploaded_file.getvalue() or b"") if hasattr(uploaded_file, "getvalue") else b""
    if not raw_bytes:
        return {"ok": False, "text": "", "error": "Tệp đính kèm rỗng."}

    try:
        if filename.endswith(".csv"):
            df = _read_csv_smart(raw_bytes)
            return {"ok": True, "text": _clean_and_limit(_format_dataframe(df, "CSV"), max_chars), "error": None}

        if filename.endswith(_TEXT_EXTS):
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            return {"ok": True, "text": _clean_and_limit(text, max_chars), "error": None}

        if filename.endswith((".xlsx", ".xls")):
            engine = "openpyxl" if filename.endswith(".xlsx") else None
            excel_file = pd.ExcelFile(io.BytesIO(raw_bytes), engine=engine)
            sheets_out = []
            for sheet_name in excel_file.sheet_names:
                df = excel_file.parse(sheet_name)
                sheets_out.append(_format_dataframe(df, f"Sheet: {sheet_name}"))
            return {"ok": True, "text": _clean_and_limit("\n\n".join(sheets_out), max_chars), "error": None}

        if filename.endswith(".pdf"):
            reader = PdfReader(io.BytesIO(raw_bytes))
            pages = []
            for idx, page in enumerate(reader.pages, start=1):
                page_text = (page.extract_text() or "").strip()
                if page_text:
                    pages.append(f"[Trang {idx}]\n{page_text}")
            joined = "\n\n".join(pages)
            if not joined.strip():
                return {
                    "ok": False,
                    "needs_vision": True,
                    "text": "",
                    "error": "PDF dạng ảnh scan — đang chuyển sang chế độ đọc hình ảnh.",
                }
            return {"ok": True, "text": _clean_and_limit(joined, max_chars), "error": None}

        if filename.endswith(".docx"):
            doc = Document(io.BytesIO(raw_bytes))
            paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
            tables_text = []
            for t_idx, table in enumerate(doc.tables, start=1):
                rows = [
                    " | ".join(cell.text.strip() for cell in row.cells if cell.text is not None)
                    for row in table.rows
                ]
                rows = [r for r in rows if r.strip(" |")]
                if rows:
                    tables_text.append(f"[Bảng {t_idx}]\n" + "\n".join(rows))
            combined = "\n".join(paragraphs + tables_text).strip()
            if not combined:
                return {"ok": False, "text": "", "error": "File .docx không có chữ."}
            return {"ok": True, "text": _clean_and_limit(combined, max_chars), "error": None}

        return {"ok": False, "text": "", "error": f"Chưa hỗ trợ định dạng tệp: {getattr(uploaded_file, 'name', 'file')}"}
    except Exception as e:
        return {"ok": False, "text": "", "error": f"Lỗi khi đọc tệp '{getattr(uploaded_file, 'name', 'file')}': {e}"}
