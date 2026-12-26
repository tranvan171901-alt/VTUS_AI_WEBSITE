from __future__ import annotations

"""
modules/output_formatter.py
Chuẩn hóa đầu ra Markdown, LaTeX và loại bỏ triệt để thẻ HTML <br> thừa cho VTUS AI:
- Chuyển đổi <br>, <br/>, <br /> (không phân biệt hoa/thường) thành xuống dòng Markdown thuần
  hoặc dấu phân tách gọn gàng (' / ') bên trong ô bảng Markdown để không làm vỡ bảng.
- BẢO VỆ tuyệt đối:
  * Fenced code blocks (```...``` và ~~~...~~~, kể cả block đang mở khi streaming)
  * Inline code spans (`...`)
  * Ký hiệu tiếng Việt, liên kết, trích dẫn và công thức toán LaTeX.
- Xử lý thống nhất cho cả streaming và non-streaming mà không cần bật unsafe_allow_html=True.
"""

import re
from typing import List

_GREEK_TO_LATEX = {
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "ε": r"\varepsilon",
    "ζ": r"\zeta",
    "η": r"\eta",
    "θ": r"\theta",
    "λ": r"\lambda",
    "μ": r"\mu",
    "ν": r"\nu",
    "π": r"\pi",
    "ρ": r"\rho",
    "σ": r"\sigma",
    "τ": r"\tau",
    "φ": r"\varphi",
    "χ": r"\chi",
    "ψ": r"\psi",
    "ω": r"\omega",
}

_HTML_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_HTML_SUB_MATH_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_])([α-ωΑ-ΩA-Za-z])\s*<sub>\s*([A-Za-z0-9+\-_=,]+)\s*</sub>",
    re.IGNORECASE,
)
_HTML_SUP_MATH_RE = re.compile(
    r"(?<![A-Za-zÀ-ỹ0-9_])([α-ωΑ-ΩA-Za-z0-9)])\s*<sup>\s*([A-Za-z0-9+\-_=,]+)\s*</sup>",
    re.IGNORECASE,
)
_FENCED_CODE_SPLIT_RE = re.compile(
    r"((?:```|~~~)[^\n]*\n[\s\S]*?(?:\n(?:```|~~~)[ \t]*(?=\n|$)|$))"
)
_INLINE_CODE_SPLIT_RE = re.compile(r"(`+[^`]*?`+)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")


def _replace_html_sub(match: re.Match[str]) -> str:
    base = match.group(1)
    sub = match.group(2).strip()
    latex_base = _GREEK_TO_LATEX.get(base, base)
    return f"${latex_base}_{{{sub}}}$"


def _replace_html_sup(match: re.Match[str]) -> str:
    base = match.group(1)
    sup = match.group(2).strip()
    latex_base = _GREEK_TO_LATEX.get(base, base)
    return f"${latex_base}^{{{sup}}}$"


def _looks_like_table_row(line: str) -> bool:
    stripped = line.strip()
    if not stripped or "|" not in stripped:
        return False
    if _TABLE_SEP_RE.match(stripped):
        return True
    if stripped.startswith("|") or stripped.endswith("|"):
        return stripped.count("|") >= 2
    return stripped.count("|") >= 2


def _normalize_br_in_table_cell_line(line: str) -> str:
    # Trong bảng Markdown (GFM), chèn newline bên trong ô sẽ phá vỡ cấu trúc hàng;
    # thay <br> bằng dấu phân cách sạch ' • ' hoặc ' / ' giữ nguyên toàn bộ nội dung.
    if not _HTML_BR_RE.search(line):
        return line

    def _sub_br(m: re.Match[str]) -> str:
        return " ; "

    # Nếu các phần sau <br> bắt đầu bằng dấu gạch đầu dòng/số -> dùng ' · ' cho thoáng
    cleaned = _HTML_BR_RE.sub(_sub_br, line)
    cleaned = re.sub(r"\s*;\s*;\s*", " ; ", cleaned)
    cleaned = re.sub(r"\|\s*;\s*", "| ", cleaned)
    cleaned = re.sub(r"\s*;\s*\|", " |", cleaned)
    return cleaned


def _normalize_prose_chunk(segment: str, *, is_table_line: bool) -> str:
    if is_table_line:
        segment = _normalize_br_in_table_cell_line(segment)
    else:
        # Chuyển <br> giữa 2 đoạn text thành Markdown hard break (2 dấu cách + newline)
        segment = _HTML_BR_RE.sub("  \n", segment)
        # Tránh thừa khoảng trắng ở dòng trống
        segment = re.sub(r"[ \t]+\n[ \t]+\n", "\n\n", segment)
    segment = _HTML_SUB_MATH_RE.sub(_replace_html_sub, segment)
    segment = _HTML_SUP_MATH_RE.sub(_replace_html_sup, segment)
    segment = re.sub(r"\\\[\s*(.*?)\s*\\\]", r"\n$$\n\1\n$$\n", segment, flags=re.DOTALL)
    segment = re.sub(r"\\\(\s*(.*?)\s*\\\)", r"$\1$", segment, flags=re.DOTALL)
    return segment


def _normalize_line_preserving_inline_code(line: str, *, is_table_line: bool) -> str:
    tokens = _INLINE_CODE_SPLIT_RE.split(line)
    out: List[str] = []
    for idx, tok in enumerate(tokens):
        if idx % 2 == 1:
            # Inline code span: giữ nguyên tuyệt đối (vd: `<br>`)
            out.append(tok)
        else:
            out.append(_normalize_prose_chunk(tok, is_table_line=is_table_line))
    return "".join(out)


def _normalize_outside_fenced_code(block: str, *, streaming: bool = False) -> str:
    if not block:
        return block

    # Xử lý khối \[ ... \] trải nhiều dòng trước khi tách theo dòng
    block = re.sub(r"\\\[\s*([\s\S]*?)\s*\\\]", r"\n$$\n\1\n$$\n", block)

    lines = block.splitlines(keepends=False)
    normalized_lines: List[str] = []
    for raw_line in lines:
        if re.match(r"^\s*undefined\s*$", raw_line):
            continue
        is_tbl = _looks_like_table_row(raw_line)
        norm = _normalize_line_preserving_inline_code(raw_line, is_table_line=is_tbl)
        # Chuẩn hóa dòng bị sinh ra nhiều newline từ <br>
        if "\n" in norm:
            normalized_lines.extend(norm.split("\n"))
        else:
            normalized_lines.append(norm)

    text = "\n".join(normalized_lines)
    # Chuẩn hóa heading liền kề thiếu dòng trống phía trước (trừ đầu văn bản)
    text = re.sub(r"([^\n])\n(#{1,6}\s+)", r"\1\n\n\2", text)
    # Không để > 2 dòng trống liên tiếp
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text if streaming else text.strip()


def normalize_markdown_output(text: str, *, streaming: bool = False) -> str:
    """
    Chuẩn hóa toàn bộ câu trả lời Markdown từ mọi provider (Gemini, Groq, OpenRouter, NVIDIA):
    - Xử lý triệt để <br>, <br/>, <br /> ngoài code block & inline code.
    - Bảo vệ bảng Markdown, LaTeX, liên kết và nội dung tiếng Việt.
    - Nhất quán giữa streaming và non-streaming.
    """
    if not text:
        return ""
    raw = text.replace("\r\n", "\n").replace("\r", "\n")

    # Tách các fenced code block (hỗ trợ cả ``` và ~~~, kể cả chưa đóng khi đang streaming)
    parts: List[str] = []
    pos = 0
    in_fence = False
    fence_marker = ""
    buf: List[str] = []
    lines = raw.splitlines(keepends=True)
    for ln in lines:
        stripped = ln.lstrip()
        if not in_fence:
            m_open = re.match(r"^(```|~~~)", stripped)
            if m_open:
                if buf:
                    parts.append(_normalize_outside_fenced_code("".join(buf), streaming=streaming))
                    buf = []
                in_fence = True
                fence_marker = m_open.group(1)
                buf.append(ln)
            else:
                buf.append(ln)
        else:
            buf.append(ln)
            if stripped.startswith(fence_marker) and stripped[len(fence_marker):].strip() == "":
                parts.append("".join(buf))
                buf = []
                in_fence = False
                fence_marker = ""
        pos += len(ln)

    if buf:
        tail = "".join(buf)
        if in_fence:
            parts.append(tail)
        else:
            parts.append(_normalize_outside_fenced_code(tail, streaming=streaming))

    merged = "\n".join(p.rstrip("\n") if i < len(parts) - 1 else p for i, p in enumerate(parts))
    merged = re.sub(r"\n{3,}", "\n\n", merged)
    return merged if streaming else merged.strip()


def contains_raw_html_br(text: str) -> bool:
    """Kiểm tra xem còn thẻ <br> trần nằm NGOÀI code block / inline code hay không."""
    if not text:
        return False
    in_fence = False
    fence_marker = ""
    for ln in text.splitlines():
        stripped = ln.lstrip()
        if not in_fence:
            m_open = re.match(r"^(```|~~~)", stripped)
            if m_open:
                in_fence = True
                fence_marker = m_open.group(1)
                continue
            tokens = _INLINE_CODE_SPLIT_RE.split(ln)
            for idx, tok in enumerate(tokens):
                if idx % 2 == 0 and _HTML_BR_RE.search(tok):
                    return True
        else:
            if stripped.startswith(fence_marker) and stripped[len(fence_marker):].strip() == "":
                in_fence = False
                fence_marker = ""
    return False
