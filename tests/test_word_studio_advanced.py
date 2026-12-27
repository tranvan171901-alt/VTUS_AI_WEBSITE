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


if __name__ == "__main__":
    unittest.main()
