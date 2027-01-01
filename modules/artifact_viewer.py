from __future__ import annotations

"""
modules/artifact_viewer.py
Trích xuất và hiển thị Artifact / Canvas (HTML, SVG, CSV, Markdown/Code)
trong khung xem trước bên phải (cạnh Word Studio).
- An toàn: HTML/SVG luôn được nhúng qua `data:` URI trong `st.iframe` (tách biệt DOM).
"""

import base64
import csv
import io
import re
from typing import Any, Dict, List, Optional

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\r?\n(.*?)```", re.DOTALL)

_PREVIEWABLE_LANGS = {
    "html": ("HTML Preview", "text/html", ".html"),
    "htm": ("HTML Preview", "text/html", ".html"),
    "svg": ("SVG Preview", "image/svg+xml", ".svg"),
    "csv": ("Bảng CSV", "text/csv", ".csv"),
    "tsv": ("Bảng TSV", "text/tab-separated-values", ".tsv"),
    "json": ("Dữ liệu JSON", "application/json", ".json"),
    "python": ("Mã Python", "text/x-python", ".py"),
    "py": ("Mã Python", "text/x-python", ".py"),
}


def extract_artifacts_from_markdown(md_text: str) -> List[Dict[str, str]]:
    """Tìm các block mã có thể xem trước thành Artifact / Canvas từ câu trả lời."""
    text = str(md_text or "")
    out: List[Dict[str, str]] = []
    for idx, match in enumerate(_FENCE_RE.finditer(text), start=1):
        lang = (match.group(1) or "").strip().lower()
        body = (match.group(2) or "").strip()
        if not body or lang not in _PREVIEWABLE_LANGS:
            continue
        label, mime, ext = _PREVIEWABLE_LANGS[lang]
        # Bỏ qua snippet quá ngắn (< 3 dòng) trừ SVG/HTML thực
        if lang in ("python", "py", "json") and len(body.splitlines()) < 3:
            continue
        out.append(
            {
                "id": f"art_{idx}",
                "lang": "html" if lang == "htm" else ("python" if lang == "py" else lang),
                "label": f"{label} #{idx}",
                "mime": mime,
                "ext": ext,
                "content": body,
            }
        )
    return out


def build_sandboxed_html(artifact: Dict[str, str]) -> str:
    """Bọc HTML/SVG sạch để hiển thị an toàn qua iframe data URI."""
    lang = artifact.get("lang", "html")
    body = artifact.get("content", "")
    if lang == "svg":
        return (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<style>html,body{margin:0;padding:16px;background:#ffffff;display:flex;"
            "align-items:center;justify-content:center;min-height:100vh;box-sizing:border-box;}"
            "svg{max-width:100%;height:auto;}</style></head>"
            f"<body>{body}</body></html>"
        )
    low = body.lower()
    if "<html" in low or "<!doctype" in low:
        return body
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<style>body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;"
        "padding:18px;margin:0;line-height:1.5;color:#111827;background:#ffffff;}</style>"
        f"</head><body>{body}</body></html>"
    )


def html_to_data_uri(html_text: str) -> str:
    encoded = base64.b64encode((html_text or "").encode("utf-8")).decode("ascii")
    return f"data:text/html;charset=utf-8;base64,{encoded}"


def parse_csv_rows(content: str, delimiter: str = ",") -> Optional[List[List[str]]]:
    raw = (content or "").strip()
    if not raw:
        return None
    try:
        reader = csv.reader(io.StringIO(raw), delimiter=delimiter)
        rows = [r for r in reader if any(c.strip() for c in r)]
        return rows if len(rows) >= 2 else None
    except Exception:
        return None


def suggest_artifact_filename(artifact: Dict[str, str], prefix: str = "vtus_artifact") -> str:
    ext = artifact.get("ext") or ".txt"
    safe_id = "".join(ch for ch in str(artifact.get("id") or "1") if ch.isalnum() or ch == "_")
    return f"{prefix}_{safe_id}{ext}"
