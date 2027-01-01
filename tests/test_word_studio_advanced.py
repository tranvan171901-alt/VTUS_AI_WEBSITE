from __future__ import annotations

import base64
import io
from pathlib import Path
import unittest
import zipfile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image
from streamlit.testing.v1 import AppTest

from modules import word_exporter, word_omml

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _tiny_png_data_uri() -> str:
    img = Image.new("RGB", (32, 32), (0, 217, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class TestWordStudioAdvanced(unittest.TestCase):
    def test_omml_native_equations_in_docx_xml(self) -> None:
        md = (
            "# Phương trình toán học\n\n"
            "Công thức inline: $\\frac{a}{b} + \\sqrt{x^2 + 1} \\leq \\Delta$.\n\n"
            "$$\\sum_{i=1}^{n} x_i^2 = \\int_{0}^{1} f(t) dt$$"
        )
        docx_bytes = word_exporter.markdown_to_docx_bytes(md, use_omml=True)
        with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
            xml_txt = zf.read("word/document.xml").decode("utf-8")

        self.assertIn("m:oMath", xml_txt)
        self.assertIn("m:oMathPara", xml_txt)
        self.assertIn("<m:f>", xml_txt)      # fraction
        self.assertIn("<m:rad>", xml_txt)    # square root
        self.assertIn("<m:nary>", xml_txt)   # sum / integral
        self.assertIn("<m:sSup>", xml_txt)   # superscript
        self.assertIn("∑", xml_txt)
        self.assertIn("∫", xml_txt)

        # Kiểm tra parser xử lý an toàn biểu thức lỗi mà không crash
        bad = word_omml.build_omath_element(r"\frac{a}{b")
        self.assertTrue(bad.tag.endswith("oMath"))

    def test_embedded_image_and_paragraph_alignment_in_docx_and_preview(self) -> None:
        img_uri = _tiny_png_data_uri()
        md = (
            '<p align="center"># BÁO CÁO CÓ ẢNH</p>\n\n'
            '<p align="right">Hà Nội, ngày 27/12/2026</p>\n\n'
            '<p align="justify">Nội dung căn đều hai bên cho tài liệu chuyên nghiệp.</p>\n\n'
            f"![Biểu đồ minh họa]({img_uri})\n"
        )
        docx_bytes = word_exporter.markdown_to_docx_bytes(md, use_omml=True)
        with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
            names = zf.namelist()
        self.assertTrue(any(n.startswith("word/media/image") for n in names))

        doc = Document(io.BytesIO(docx_bytes))
        aligns = [p.alignment for p in doc.paragraphs if p.text.strip()]
        self.assertIn(WD_ALIGN_PARAGRAPH.CENTER, aligns)
        self.assertIn(WD_ALIGN_PARAGRAPH.RIGHT, aligns)
        self.assertIn(WD_ALIGN_PARAGRAPH.JUSTIFY, aligns)

        pv_html = word_exporter.markdown_to_preview_html(md)
        self.assertIn("text-align:center;", pv_html)
        self.assertIn("text-align:right;", pv_html)
        self.assertIn("data:image/png;base64,", pv_html)

    def test_live_editor_has_table_image_alignment_and_spellcheck_off(self) -> None:
        src = (Path(__file__).resolve().parent.parent / "modules" / "word_editor_v2.py").read_text(encoding="utf-8")
        self.assertIn('data-action="table"', src)
        self.assertIn('data-action="image"', src)
        self.assertIn('addEventListener("paste"', src)
        self.assertIn('data-cmd="justifyLeft"', src)
        self.assertIn('data-cmd="justifyCenter"', src)
        self.assertIn('data-cmd="justifyRight"', src)
        self.assertIn('data-cmd="justifyFull"', src)
        self.assertIn('spellcheck="false"', src)

    def test_clear_word_button_and_undo_delete(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=20)
        at.session_state["word_pane_open"] = True
        at.session_state["word_doc_title"] = "Bản nháp thử"
        at.session_state["word_doc_markdown"] = "# Bản nháp thử\n\nNội dung cần xóa để mở tài liệu khác."
        at.run()
        self.assertFalse(at.exception)

        clear_btn = next((b for b in at.button if b.key == "word_btn_clear"), None)
        self.assertIsNotNone(clear_btn)
        clear_btn.click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["word_doc_markdown"], "")

        undo_btn = next((b for b in at.button if b.key == "word_btn_undo_delete"), None)
        self.assertIsNotNone(undo_btn)
        undo_btn.click().run()
        self.assertFalse(at.exception)
        self.assertIn("Bản nháp thử", at.session_state["word_doc_markdown"])

    def test_numbered_list_autoincrement_margins_and_responsive_css(self) -> None:
        import io
        import re
        from pathlib import Path
        import zipfile
        from docx import Document
        from modules.word_exporter import (
            docx_bytes_to_markdown,
            markdown_to_docx_bytes,
            markdown_to_preview_html,
        )

        md_spaced = (
            "# Danh sách kiểm thử\n\n"
            "1. Bước một\n\n"
            "2. Bước hai\n\n"
            "3. Bước ba\n"
        )
        # Kiểm tra preview HTML: giữ 1 thẻ <ol> duy nhất dù có dòng trống giữa các mục
        pv = markdown_to_preview_html(md_spaced)
        self.assertEqual(pv.count("<ol"), 1)
        self.assertEqual(pv.count("<li>"), 3)
        self.assertIn("padding: 52px 60px 56px", pv)

        # Hỗ trợ <ol start="N"> khi bắt đầu khác 1
        pv_start = markdown_to_preview_html("3. Mục ba\n4. Mục bốn\n")
        self.assertIn('<ol start="3">', pv_start)

        # Kiểm tra .docx: lề A4 rộng hơn & cùng 1 OOXML numId cho cả 3 mục đánh số
        docx_bytes = markdown_to_docx_bytes(md_spaced, use_omml=False)
        doc = Document(io.BytesIO(docx_bytes))
        sec = doc.sections[0]
        self.assertAlmostEqual(sec.top_margin.cm, 2.5, places=1)
        self.assertAlmostEqual(sec.bottom_margin.cm, 2.5, places=1)
        self.assertAlmostEqual(sec.left_margin.cm, 3.0, places=1)
        self.assertAlmostEqual(sec.right_margin.cm, 2.0, places=1)

        with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8")
        num_ids = re.findall(r'<w:numId w:val="(\d+)"', xml)
        self.assertEqual(len(num_ids), 3)
        self.assertEqual(len(set(num_ids)), 1)

        # Kiểm tra round-trip docx -> markdown: phải tăng dần 1., 2., 3.
        md_back = docx_bytes_to_markdown(docx_bytes)
        self.assertIn("1. Bước một", md_back)
        self.assertIn("2. Bước hai", md_back)
        self.assertIn("3. Bước ba", md_back)

        # Kiểm tra CSS responsive Word Studio & sidebar
        root = Path(__file__).resolve().parent.parent
        editor_src = (root / "modules" / "word_editor_v2.py").read_text(encoding="utf-8")
        theme_src = (root / "modules" / "ui_theme.py").read_text(encoding="utf-8")
        self.assertIn("box-sizing: border-box", editor_src)
        self.assertIn("overflow-x: auto", editor_src)
        self.assertIn("@media (max-width: 640px)", editor_src)
        self.assertIn("flex-wrap: wrap", editor_src)
        self.assertIn("flex-wrap: wrap", theme_src)
        self.assertIn("min-width: 0", theme_src)


if __name__ == "__main__":
    unittest.main()
