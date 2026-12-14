import io
import pandas as pd
from pypdf import PdfReader
from docx import Document

_TEXT_EXTS = (
    ".txt", ".md", ".py", ".js", ".ts", ".tsx", ".jsx",
    ".json", ".html", ".css", ".sql", ".yaml", ".yml",
)


def _clean_and_limit(text: str, max_chars: int = 60000) -> str:
    lines = [line.rstrip() for line in (text or "").splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] + "\n...[Đã cắt bớt để giữ tốc độ phản hồi]..."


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

    filename = (uploaded_file.name or "").lower()
    raw_bytes = bytes(uploaded_file.getvalue() or b"")
    if not raw_bytes:
        return {"ok": False, "text": "", "error": "Tệp đính kèm rỗng."}

    try:
        if filename.endswith(_TEXT_EXTS):
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            return {"ok": True, "text": _clean_and_limit(text, max_chars), "error": None}

        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw_bytes))
            return {"ok": True, "text": _clean_and_limit(_format_dataframe(df, "CSV"), max_chars), "error": None}

        if filename.endswith((".xlsx", ".xls")):
            excel_file = pd.ExcelFile(io.BytesIO(raw_bytes))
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

        return {"ok": False, "text": "", "error": f"Chưa hỗ trợ định dạng tệp: {uploaded_file.name}"}
    except Exception as e:
        return {"ok": False, "text": "", "error": f"Lỗi khi đọc tệp '{uploaded_file.name}': {e}"}
