from __future__ import annotations
import io
import re
from docx import Document
from docx.shared import Pt

_WORD_INTENT_RE = re.compile(
    r"(?:tạo|xuất|làm|viết|soạn|chuyển|lưu|gửi).{0,25}\b(?:file\s*)?(?:word|docx|\.docx)\b"
    r"|\b(?:file\s*)?(?:word|docx|\.docx)\b.{0,20}(?:giúp|cho\s*tôi|nhé|được\s*không)",
    re.IGNORECASE,
)


def wants_word_file(prompt: str) -> bool:
    """Kiểm tra người dùng có đang yêu cầu tạo file Word không."""
    return bool(_WORD_INTENT_RE.search(prompt or ""))


def _add_formatted_paragraph(doc: Document, text: str, style: str | None = None) -> None:
    """Chuyển đoạn văn có định dạng **in đậm** sang run của python-docx."""
    p = doc.add_paragraph(style=style)
    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            run = p.add_run(part[2:-2])
            run.bold = True
        else:
            p.add_run(part)


def markdown_to_docx_bytes(markdown_text: str, default_title: str = "Tài liệu VTUS AI") -> bytes:
    """Chuyển văn bản Markdown của AI thành dữ liệu nhị phân file .docx."""
    doc = Document()

    # Cài font chữ mặc định dễ đọc cho tiếng Việt
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(13)

    lines = (markdown_text or "").splitlines()
    has_heading = any(line.strip().startswith("#") for line in lines)
    if not has_heading:
        doc.add_heading(default_title, level=1)

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("### "):
            doc.add_heading(line[4:].replace("**", ""), level=3)
        elif line.startswith("## "):
            doc.add_heading(line[3:].replace("**", ""), level=2)
        elif line.startswith("# "):
            doc.add_heading(line[2:].replace("**", ""), level=1)
        elif line.startswith(("- ", "* ", "• ")):
            _add_formatted_paragraph(doc, line[2:].strip(), style="List Bullet")
        elif re.match(r"^\d+\.\s+", line):
            clean_item = re.sub(r"^\d+\.\s+", "", line)
            _add_formatted_paragraph(doc, clean_item, style="List Number")
        else:
            _add_formatted_paragraph(doc, line)

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()
