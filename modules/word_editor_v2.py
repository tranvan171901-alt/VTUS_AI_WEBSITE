from __future__ import annotations

"""
modules/word_editor_v2.py
Trình xem trước & chỉnh sửa TRỰC TIẾP trên trang A4 (WYSIWYG contenteditable) dùng Streamlit CCv2.
- Chỉnh sửa ngay trên mặt giấy A4 giống Microsoft Word, KHÔNG cần chuyển tab "Chỉnh sửa".
- Thanh công cụ đầy đủ: Hoàn tác, Đậm/Nghiêng/Gạch chân, H1/H2/P, Danh sách,
  Căn lề từng đoạn (Trái/Giữa/Phải/Đều), Chèn bảng 3x3 nhanh, Chèn/Dán ảnh trực tiếp (Ctrl+V),
  Chèn nhanh kí hiệu toán học.
- Tắt kiểm tra chính tả trình duyệt (spellcheck="false").
- Tự đồng bộ ngược về Markdown trong session_state sau khi ngừng gõ hoặc khi nhấn Lưu.
"""

from collections.abc import Callable
from typing import Any

import streamlit as st

_EDITOR_CSS = """
.vw-wrap, .vw-wrap * {
  box-sizing: border-box;
}
.vw-wrap {
  width: 100%;
  max-width: 100%;
  min-width: 0;
  border: 1px solid #cbd5e1;
  border-radius: 8px;
  overflow: hidden;
  background: #e5e9f0;
  font-family: 'Inter', 'Segoe UI', sans-serif;
}
.vw-toolbar {
  width: 100%;
  max-width: 100%;
  min-width: 0;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 4px;
  padding: 7px 10px;
  background: #f8fafc;
  border-bottom: 1px solid #cbd5e1;
  overflow-x: hidden;
}
.vw-sep {
  width: 1px;
  height: 18px;
  background: #cbd5e1;
  margin: 0 2px;
  flex: 0 0 auto;
}
.vw-btn {
  flex: 0 0 auto;
  white-space: nowrap;
  border: 1px solid #cbd5e1;
  background: #ffffff;
  color: #0f172a;
  border-radius: 5px;
  padding: 3px 7px;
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
  width: 100%;
  max-width: 100%;
  min-width: 0;
  display: flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 5px 10px;
  background: #f1f5f9;
  border-bottom: 1px solid #e2e8f0;
  overflow-x: auto;
  -webkit-overflow-scrolling: touch;
}
.vw-sym {
  flex: 0 0 auto;
  border: 1px solid #dbe2ea;
  background: #fff;
  color: #1e293b;
  border-radius: 4px;
  padding: 2px 6px;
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
  padding: 0 4px;
  max-width: 100%;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.vw-desk {
  width: 100%;
  max-width: 100%;
  min-width: 0;
  padding: 22px 18px 34px;
  display: flex;
  justify-content: center;
  max-height: 620px;
  overflow-y: auto;
  overflow-x: hidden;
}
.vw-page {
  width: 100%;
  max-width: 794px;
  min-width: 0;
  min-height: 760px;
  background: #ffffff;
  color: #111827;
  border: 1px solid #d1d5db;
  box-shadow: 0 6px 24px rgba(15, 23, 42, 0.08);
  border-radius: 4px;
  padding: 48px 58px 54px;
  display: flex;
  flex-direction: column;
}
.vw-hdr, .vw-ftr {
  display: flex;
  justify-content: space-between;
  gap: 10px;
  font-size: 11px;
  color: #64748b;
  font-family: 'Inter', 'Segoe UI', sans-serif;
}
.vw-hdr {
  border-bottom: 1px solid #e5e7eb;
  padding-bottom: 8px;
  margin-bottom: 20px;
}
.vw-ftr {
  border-top: 1px solid #e5e7eb;
  padding-top: 8px;
  margin-top: 26px;
}
.vw-body {
  flex: 1;
  min-width: 0;
  outline: none;
  color: #111827;
  word-break: break-word;
  overflow-wrap: anywhere;
}
.vw-body:focus {
  outline: 1px dashed rgba(37, 99, 235, 0.35);
  outline-offset: 6px;
}
.vw-body img {
  max-width: 100%;
  height: auto;
  display: block;
  margin: 12px auto;
  border-radius: 4px;
  border: 1px solid #e2e8f0;
}
.vw-body h1 {
  font-size: 1.55em;
  margin: 0 0 14px;
  padding-bottom: 6px;
  border-bottom: 2px solid rgba(30, 58, 95, 0.16);
}
.vw-body h2 { font-size: 1.26em; margin: 20px 0 8px; }
.vw-body h3 { font-size: 1.1em; margin: 14px 0 6px; }
.vw-body p { margin: 0 0 10px; }
.vw-body ul, .vw-body ol { margin: 6px 0 14px; padding-left: 26px; }
.vw-body li { margin-bottom: 4px; }
.vw-body blockquote {
  margin: 10px 0 14px;
  padding: 8px 14px;
  border-left: 4px solid #2563eb;
  background: #f8fafc;
}
.vw-body table {
  display: block;
  width: 100%;
  max-width: 100%;
  overflow-x: auto;
  border-collapse: collapse;
  margin: 12px 0 16px;
  font-size: 0.92em;
}
.vw-body th, .vw-body td { border: 1px solid #cbd5e1; padding: 6px 9px; text-align: left; }
.vw-body th { background: #eef2ff; font-weight: 700; }
@media (max-width: 900px) {
  .vw-page {
    padding: 36px 38px 40px;
  }
  .vw-btn-save {
    margin-left: 0;
  }
  .vw-status {
    flex-basis: 100%;
    order: 99;
    padding-top: 2px;
  }
}
@media (max-width: 640px) {
  .vw-toolbar {
    padding: 6px 6px;
    gap: 3px;
  }
  .vw-btn {
    padding: 3px 6px;
    font-size: 11px;
  }
  .vw-sep {
    display: none;
  }
  .vw-sym-row {
    flex-wrap: nowrap;
    padding: 4px 6px;
  }
  .vw-desk {
    padding: 12px 8px 20px;
    max-height: 480px;
  }
  .vw-page {
    padding: 24px 20px 28px;
    min-height: 440px;
  }
}
"""

_EDITOR_JS = """
const SYMBOLS = ["±","×","÷","≈","≠","≤","≥","∞","√","∑","∫","∂","Δ","α","β","γ","λ","π","σ","Ω","→","⇒","⇔","°","²","³","₀","₁","₂"];

function getAlign(el) {
  const raw = (el.getAttribute && el.getAttribute("align")) || (el.style && el.style.textAlign) || "";
  const a = String(raw).toLowerCase().trim();
  if (a === "center" || a === "right" || a === "left" || a === "justify") return a;
  return "";
}

function wrapAlign(text, align) {
  if (!align || align === "left") return text;
  return `<p align="${align}">${text}</p>`;
}

function htmlToMarkdown(root) {
  function inline(node) {
    if (node.nodeType === Node.TEXT_NODE) return node.nodeValue || "";
    if (node.nodeType !== Node.ELEMENT_NODE) return "";
    const tag = node.tagName.toLowerCase();
    if (tag === "img") {
      const src = node.getAttribute("src") || "";
      const alt = (node.getAttribute("alt") || "Ảnh").replace(/[\\[\\]]/g, "");
      if (src.startsWith("data:image/") || src.startsWith("http://") || src.startsWith("https://")) {
        return `![${alt}](${src})`;
      }
      return "";
    }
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
    const align = getAlign(el);
    if (tag === "img") {
      const imgMd = inline(el).trim();
      if (imgMd) lines.push(imgMd);
    } else if (tag === "h1") lines.push(align && align !== "left" ? `<p align="${align}"># ${inline(el).trim()}</p>` : "# " + inline(el).trim());
    else if (tag === "h2") lines.push(align && align !== "left" ? `<p align="${align}">## ${inline(el).trim()}</p>` : "## " + inline(el).trim());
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
      if (txt) {
        if (txt.startsWith("![") && txt.endsWith(")")) lines.push(txt);
        else lines.push(wrapAlign(txt, align));
      }
    }
  });
  return lines.join("\\n\\n").trim();
}

function fileToScaledDataUrl(file, cb) {
  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = () => {
      const maxW = 960;
      let w = img.width;
      let h = img.height;
      if (w > maxW) {
        h = Math.round(h * maxW / w);
        w = maxW;
      }
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, w, h);
      const isPng = file.type === "image/png";
      cb(canvas.toDataURL(isPng ? "image/png" : "image/jpeg", 0.85));
    };
    img.src = reader.result;
  };
  reader.readAsDataURL(file);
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
        <span class="vw-sep"></span>
        <button class="vw-btn" data-blk="h1" title="Tiêu đề 1">H1</button>
        <button class="vw-btn" data-blk="h2" title="Tiêu đề 2">H2</button>
        <button class="vw-btn" data-blk="p" title="Đoạn văn">P</button>
        <button class="vw-btn" data-cmd="insertUnorderedList" title="Danh sách chấm">•</button>
        <button class="vw-btn" data-cmd="insertOrderedList" title="Danh sách số">1.</button>
        <span class="vw-sep"></span>
        <button class="vw-btn" data-cmd="justifyLeft" title="Căn trái">≡L</button>
        <button class="vw-btn" data-cmd="justifyCenter" title="Căn giữa">≡C</button>
        <button class="vw-btn" data-cmd="justifyRight" title="Căn phải">≡R</button>
        <button class="vw-btn" data-cmd="justifyFull" title="Căn đều">≡J</button>
        <span class="vw-sep"></span>
        <button class="vw-btn" data-action="table" title="Chèn bảng 3x3">⊞ Bảng</button>
        <button class="vw-btn" data-action="image" title="Chèn ảnh (hoặc Ctrl+V dán ảnh)">🖼 Ảnh</button>
        <input type="file" accept="image/*" class="vw-img-input" style="display:none;" />
        <span class="vw-status">Nhấn trực tiếp để sửa · Ctrl+V dán ảnh</span>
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
    const imgInput = wrap.querySelector(".vw-img-input");
    let timer = null;

    const pushSync = () => {
      const md = htmlToMarkdown(body);
      statusEl.textContent = "Đã đồng bộ";
      setTriggerValue("doc_md", md);
    };

    const scheduleSync = () => {
      statusEl.textContent = "Đang sửa...";
      if (timer) window.clearTimeout(timer);
      timer = window.setTimeout(pushSync, 1000);
    };

    wrap.querySelectorAll("[data-cmd]").forEach((btn) => {
      btn.addEventListener("mousedown", (e) => {
        e.preventDefault();
        body.focus();
        document.execCommand(btn.getAttribute("data-cmd"), false, null);
        scheduleSync();
      });
    });
    wrap.querySelectorAll("[data-blk]").forEach((btn) => {
      btn.addEventListener("mousedown", (e) => {
        e.preventDefault();
        body.focus();
        document.execCommand("formatBlock", false, btn.getAttribute("data-blk"));
        scheduleSync();
      });
    });
    wrap.querySelector('[data-action="table"]').addEventListener("mousedown", (e) => {
      e.preventDefault();
      body.focus();
      const tblHtml = "<table><thead><tr><th>Cột 1</th><th>Cột 2</th><th>Cột 3</th></tr></thead><tbody><tr><td>Nội dung</td><td>Nội dung</td><td>Nội dung</td></tr><tr><td>Nội dung</td><td>Nội dung</td><td>Nội dung</td></tr></tbody></table><p></p>";
      document.execCommand("insertHTML", false, tblHtml);
      scheduleSync();
    });
    wrap.querySelector('[data-action="image"]').addEventListener("click", () => {
      imgInput.click();
    });
    imgInput.addEventListener("change", () => {
      const file = imgInput.files && imgInput.files[0];
      if (!file) return;
      fileToScaledDataUrl(file, (dataUrl) => {
        body.focus();
        const safeAlt = (file.name || "Ảnh").replace(/[<>"]/g, "");
        document.execCommand("insertHTML", false, `<p><img src="${dataUrl}" alt="${safeAlt}" /></p><p></p>`);
        pushSync();
      });
      imgInput.value = "";
    });
    body.addEventListener("paste", (e) => {
      const items = (e.clipboardData && e.clipboardData.items) || [];
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          e.preventDefault();
          const f = item.getAsFile();
          if (f) {
            fileToScaledDataUrl(f, (dataUrl) => {
              document.execCommand("insertHTML", false, `<p><img src="${dataUrl}" alt="Ảnh dán" /></p><p></p>`);
              pushSync();
            });
          }
          return;
        }
      }
    });
    wrap.querySelector('[data-action="save"]').addEventListener("click", () => {
      if (timer) window.clearTimeout(timer);
      pushSync();
    });
    body.addEventListener("input", scheduleSync);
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
