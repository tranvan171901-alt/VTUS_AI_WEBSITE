from __future__ import annotations

"""
modules/word_editor_v2.py
Trình xem trước & chỉnh sửa TRỰC TIẾP trên trang A4 (WYSIWYG contenteditable) dùng Streamlit CCv2.
- Chỉnh sửa ngay trên mặt giấy A4 giống Microsoft Word, KHÔNG cần chuyển tab "Chỉnh sửa".
- Thanh công cụ gọn: Đậm / Nghiêng / Gạch chân / H1 / H2 / Danh sách / Chèn kí hiệu toán học.
- Tự đồng bộ ngược về Markdown trong session_state sau khi ngừng gõ hoặc khi nhấn Lưu.
"""

from collections.abc import Callable
from typing import Any

import streamlit as st

_EDITOR_CSS = """
.vw-wrap {
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  overflow: hidden;
  background: #e5e9f0;
  font-family: 'Inter', 'Segoe UI', sans-serif;
}
.vw-toolbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  padding: 6px 10px;
  background: #f8fafc;
  border-bottom: 1px solid #cbd5e1;
}
.vw-btn {
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #0f172a;
  border-radius: 5px;
  padding: 3px 8px;
  font-size: 12px;
  font-weight: 600;
  cursor: pointer;
  line-height: 1.3;
}
.vw-btn:hover {
  background: #e0f2fe;
  border-color: #0284c7;
}
.vw-btn-save {
  margin-left: auto;
  background: #2563eb;
  border-color: #2563eb;
  color: #ffffff;
}
.vw-btn-save:hover {
  background: #1d4ed8;
}
.vw-sym-row {
  display: flex;
  flex-wrap: wrap;
  gap: 3px;
  padding: 4px 10px;
  background: #f1f5f9;
  border-bottom: 1px solid #e2e8f0;
}
.vw-sym {
  border: 1px solid #dbe2ea;
  background: #fff;
  color: #1e293b;
  border-radius: 4px;
  padding: 1px 6px;
  font-size: 13px;
  cursor: pointer;
  font-family: 'Cambria Math', 'DejaVu Sans', 'Segoe UI Symbol', serif;
}
.vw-sym:hover {
  background: #dbeafe;
}
.vw-status {
  font-size: 11px;
  color: #475569;
  padding: 0 6px;
}
.vw-desk {
  padding: 16px 12px 24px;
  display: flex;
  justify-content: center;
  max-height: 580px;
  overflow-y: auto;
}
.vw-page {
  width: 100%;
  max-width: 794px;
  min-height: 620px;
  background: #ffffff;
  color: #111827;
  border: 1px solid #d1d5db;
  box-shadow: 0 6px 24px rgba(15, 23, 42, 0.08);
  border-radius: 4px;
  padding: 34px 44px 40px;
  display: flex;
  flex-direction: column;
}
.vw-hdr, .vw-ftr {
  display: flex;
  justify-content: space-between;
  font-size: 11px;
  color: #64748b;
  font-family: 'Inter', 'Segoe UI', sans-serif;
}
.vw-hdr {
  border-bottom: 1px solid #e5e7eb;
  padding-bottom: 6px;
  margin-bottom: 16px;
}
.vw-ftr {
  border-top: 1px solid #e5e7eb;
  padding-top: 6px;
  margin-top: 22px;
}
.vw-body {
  flex: 1;
  outline: none;
  color: #111827;
  word-break: break-word;
}
.vw-body:focus {
  outline: 1px dashed rgba(37, 99, 235, 0.35);
  outline-offset: 6px;
}
.vw-body h1 {
  font-size: 1.55em;
  margin: 0 0 12px;
  padding-bottom: 5px;
  border-bottom: 2px solid rgba(30, 58, 95, 0.16);
}
.vw-body h2 { font-size: 1.26em; margin: 18px 0 8px; }
.vw-body h3 { font-size: 1.1em; margin: 14px 0 6px; }
.vw-body p { margin: 0 0 10px; text-align: justify; }
.vw-body ul, .vw-body ol { margin: 4px 0 12px; padding-left: 24px; }
.vw-body blockquote {
  margin: 8px 0 12px;
  padding: 8px 12px;
  border-left: 4px solid #2563eb;
  background: #f8fafc;
}
.vw-body table { width: 100%; border-collapse: collapse; margin: 10px 0 14px; font-size: 0.92em; }
.vw-body th, .vw-body td { border: 1px solid #cbd5e1; padding: 6px 9px; text-align: left; }
.vw-body th { background: #eef2ff; font-weight: 700; }
"""

_EDITOR_JS = """
const SYMBOLS = ["±","×","÷","≈","≠","≤","≥","∞","√","∑","∫","∂","Δ","α","β","γ","λ","π","σ","Ω","→","⇒","⇔","°","²","³","₀","₁","₂"];

function htmlToMarkdown(root) {
  function inline(node) {
    if (node.nodeType === Node.TEXT_NODE) return node.nodeValue || "";
    if (node.nodeType !== Node.ELEMENT_NODE) return "";
    const tag = node.tagName.toLowerCase();
    const inner = Array.from(node.childNodes).map(inline).join("");
    if (tag === "strong" || tag === "b") return inner ? `**${inner}**` : "";
    if (tag === "em" || tag === "i") return inner ? `*${inner}*` : "";
    if (tag === "u") return inner ? `<u>${inner}</u>` : "";
    if (tag === "code") return inner ? "`" + inner + "`" : "";
    if (tag === "br") return "\\n";
    if (tag === "a") {
      const href = node.getAttribute("href") || "";
      return href ? `[${inner}](${href})` : inner;
    }
    return inner;
  }

  const lines = [];
  Array.from(root.childNodes).forEach((el) => {
    if (el.nodeType === Node.TEXT_NODE) {
      const t = (el.nodeValue || "").trim();
      if (t) lines.push(t);
      return;
    }
    if (el.nodeType !== Node.ELEMENT_NODE) return;
    const tag = el.tagName.toLowerCase();
    if (tag === "h1") lines.push("# " + inline(el).trim());
    else if (tag === "h2") lines.push("## " + inline(el).trim());
    else if (tag === "h3") lines.push("### " + inline(el).trim());
    else if (tag === "h4") lines.push("#### " + inline(el).trim());
    else if (tag === "hr") lines.push("---");
    else if (tag === "blockquote") {
      lines.push("> " + inline(el).trim().replace(/\\n+/g, " "));
    } else if (tag === "pre") {
      lines.push("```\\n" + (el.innerText || "").trim() + "\\n```");
    } else if (tag === "ul") {
      Array.from(el.children).forEach((li) => lines.push("- " + inline(li).trim()));
    } else if (tag === "ol") {
      Array.from(el.children).forEach((li, idx) => lines.push(`${idx + 1}. ` + inline(li).trim()));
    } else if (tag === "table") {
      const rows = Array.from(el.querySelectorAll("tr"));
      rows.forEach((tr, rIdx) => {
        const cells = Array.from(tr.querySelectorAll("th,td")).map((c) => inline(c).trim().replace(/\\|/g, "/"));
        if (!cells.length) return;
        lines.push("| " + cells.join(" | ") + " |");
        if (rIdx === 0) lines.push("| " + cells.map(() => "---").join(" | ") + " |");
      });
    } else {
      const txt = inline(el).trim();
      if (txt) lines.push(txt);
    }
  });
  return lines.join("\\n\\n").trim();
}

export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  if (!data) return;

  let wrap = parentElement.querySelector(".vw-wrap");
  if (!wrap) {
    wrap = document.createElement("div");
    wrap.className = "vw-wrap";
    wrap.innerHTML = `
      <div class="vw-toolbar">
        <button class="vw-btn" data-cmd="undo" title="Hoàn tác">↶</button>
        <button class="vw-btn" data-cmd="bold" title="Đậm"><b>B</b></button>
        <button class="vw-btn" data-cmd="italic" title="Nghiêng"><i>I</i></button>
        <button class="vw-btn" data-cmd="underline" title="Gạch chân"><u>U</u></button>
        <button class="vw-btn" data-blk="h1" title="Tiêu đề 1">H1</button>
        <button class="vw-btn" data-blk="h2" title="Tiêu đề 2">H2</button>
        <button class="vw-btn" data-blk="p" title="Đoạn văn">P</button>
        <button class="vw-btn" data-cmd="insertUnorderedList" title="Danh sách chấm">•</button>
        <button class="vw-btn" data-cmd="insertOrderedList" title="Danh sách số">1.</button>
        <span class="vw-status">Nhấn trực tiếp vào trang A4 để sửa</span>
        <button class="vw-btn vw-btn-save" data-action="save">Lưu vào .docx</button>
      </div>
      <div class="vw-sym-row"></div>
      <div class="vw-desk">
        <div class="vw-page">
          <div class="vw-hdr"><span class="vw-ht"></span><span class="vw-hw"></span></div>
          <div class="vw-body" contenteditable="true" spellcheck="false" autocorrect="off" autocapitalize="off"></div>
          <div class="vw-ftr"><span>VTUS AI Word Studio</span><span class="vw-fp"></span></div>
        </div>
      </div>
    `;
    parentElement.appendChild(wrap);

    const symRow = wrap.querySelector(".vw-sym-row");
    SYMBOLS.forEach((s) => {
      const b = document.createElement("button");
      b.className = "vw-sym";
      b.type = "button";
      b.textContent = s;
      b.title = "Chèn " + s;
      b.addEventListener("mousedown", (e) => {
        e.preventDefault();
        const body = wrap.querySelector(".vw-body");
        body.focus();
        document.execCommand("insertText", false, s);
      });
      symRow.appendChild(b);
    });

    const body = wrap.querySelector(".vw-body");
    const statusEl = wrap.querySelector(".vw-status");
    let timer = null;

    const pushSync = () => {
      const md = htmlToMarkdown(body);
      statusEl.textContent = "Đã đồng bộ";
      setTriggerValue("doc_md", md);
    };

    wrap.querySelectorAll("[data-cmd]").forEach((btn) => {
      btn.addEventListener("mousedown", (e) => {
        e.preventDefault();
        body.focus();
        document.execCommand(btn.getAttribute("data-cmd"), false, null);
      });
    });
    wrap.querySelectorAll("[data-blk]").forEach((btn) => {
      btn.addEventListener("mousedown", (e) => {
        e.preventDefault();
        body.focus();
        document.execCommand("formatBlock", false, btn.getAttribute("data-blk"));
      });
    });
    wrap.querySelector('[data-action="save"]').addEventListener("click", () => {
      if (timer) window.clearTimeout(timer);
      pushSync();
    });
    body.addEventListener("input", () => {
      statusEl.textContent = "Đang sửa...";
      if (timer) window.clearTimeout(timer);
      timer = window.setTimeout(pushSync, 1100);
    });
  }

  const page = wrap.querySelector(".vw-page");
  const body = wrap.querySelector(".vw-body");
  const hdr = wrap.querySelector(".vw-hdr");
  const ftr = wrap.querySelector(".vw-ftr");
  const desk = wrap.querySelector(".vw-desk");

  desk.style.maxHeight = (data.height || 560) + "px";
  page.style.fontFamily = data.font_css || "'Times New Roman', serif";
  body.style.fontSize = (data.font_size_px || 15.5) + "px";
  body.style.lineHeight = String(data.line_spacing || 1.35);

  hdr.style.display = data.include_hf ? "flex" : "none";
  ftr.style.display = data.include_hf ? "flex" : "none";
  wrap.querySelector(".vw-ht").textContent = (data.title || "").slice(0, 72);
  wrap.querySelector(".vw-hw").textContent = `A4 · ${data.words || 0} từ`;
  wrap.querySelector(".vw-fp").textContent = `Ước tính ${data.est_pages || 1} trang`;

  const revKey = String(data.rev_key || "");
  if (wrap.dataset.revKey !== revKey && document.activeElement !== body) {
    wrap.dataset.revKey = revKey;
    body.innerHTML = data.body_html || "";
  }
}
"""

_WORD_EDITOR_COMPONENT = st.components.v2.component(
    "vtus_a4_live_editor",
    html="",
    css=_EDITOR_CSS,
    js=_EDITOR_JS,
    isolate_styles=False,
)


def render_editable_a4_sheet(
    *,
    body_html: str,
    title: str,
    font_css: str,
    font_size_pt: float,
    line_spacing: float = 1.35,
    include_hf: bool = True,
    words: int = 0,
    est_pages: int = 1,
    height: int = 560,
    rev_key: str = "",
    key: str = "vtus_a4_editor",
    on_doc_md_change: Callable[[], None] | None = None,
) -> str | None:
    """Hiển thị trang A4 chỉnh sửa trực tiếp, trả về Markdown đã sửa nếu người dùng cập nhật."""
    res: Any = _WORD_EDITOR_COMPONENT(
        data={
            "body_html": body_html,
            "title": title,
            "font_css": font_css,
            "font_size_px": round(float(font_size_pt) * 1.22, 1),
            "line_spacing": float(line_spacing),
            "include_hf": bool(include_hf),
            "words": int(words),
            "est_pages": int(est_pages),
            "height": int(height),
            "rev_key": rev_key,
        },
        key=key,
        on_doc_md_change=on_doc_md_change or (lambda: None),
    )
    updated = getattr(res, "doc_md", None)
    if isinstance(updated, str) and updated.strip():
        return updated.strip()
    return None
