import io
import pandas as pd
from pypdf import PdfReader
from docx import Document


def _clean_and_limit(text: str, max_chars: int = 8000) -> str:
    lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] + "\n...[Đã cắt bớt để giữ tốc độ phản hồi]..."


def extract_text_from_uploaded_file(uploaded_file, max_chars: int = 8000) -> dict:
    if uploaded_file is None:
        return {"ok": False, "text": "", "error": "Chưa có tệp nào được chọn."}

    filename = (uploaded_file.name or "").lower()
    raw_bytes = bytes(uploaded_file.getvalue() or b"")
    if not raw_bytes:
        return {"ok": False, "text": "", "error": "Tệp đính kèm rỗng."}

    try:
        if filename.endswith(".txt") or filename.endswith(".md"):
            text = raw_bytes.decode("utf-8", errors="replace").strip()
            return {"ok": True, "text": _clean_and_limit(text, max_chars), "error": None}

        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(raw_bytes))
            summary = (
                f"Kích thước bảng: {df.shape[0]} dòng x {df.shape[1]} cột\n"
                f"Các cột: {list(df.columns)}\n"
                f"5 dòng đầu:\n{df.head(5).to_string(index=False)}\n"
                f"Thống kê mô tả (nếu có số):\n{df.describe(include='number').to_string()}"
            )
            return {"ok": True, "text": _clean_and_limit(summary, max_chars), "error": None}

        if filename.endswith(".xlsx") or filename.endswith(".xls"):
            df = pd.read_excel(io.BytesIO(raw_bytes))
            summary = (
                f"Kích thước bảng: {df.shape[0]} dòng x {df.shape[1]} cột\n"
                f"Các cột: {list(df.columns)}\n"
                f"5 dòng đầu:\n{df.head(5).to_string(index=False)}"
            )
            return {"ok": True, "text": _clean_and_limit(summary, max_chars), "error": None}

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
                    "text": "",
                    "error": "PDF này là dạng ảnh scan không có lớp chữ. Hãy chụp ảnh trang cần xem để gửi vào luồng Vision.",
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
                return {
                    "ok": False,
                    "text": "",
                    "error": "File .docx không có chữ (có thể chỉ chứa ảnh hoặc bảng trống).",
                }
            return {"ok": True, "text": _clean_and_limit(combined, max_chars), "error": None}

        return {"ok": False, "text": "", "error": f"Chưa hỗ trợ định dạng tệp: {uploaded_file.name}"}
    except Exception as e:
        return {"ok": False, "text": "", "error": f"Lỗi khi đọc tệp '{uploaded_file.name}': {e}"}