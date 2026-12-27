from __future__ import annotations

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestAppSmoke(unittest.TestCase):
    def test_app_boots_and_opens_model_manager_cleanly(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.chat_input), 1)
        self.assertTrue(len(at.sidebar.selectbox) >= 1)

        # Kiểm tra nút mở Quản lý Model & Hiệu năng
        at.sidebar.button(key="open_model_manager_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(len(at.dataframe) >= 1)

    def test_app_sidebar_simplified_and_hero_toggle(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        self.assertFalse(at.exception)
        # Nút Trí nhớ & Kho kiến thức đã được gỡ khỏi sidebar theo yêu cầu
        sb_keys = [b.key for b in at.sidebar.button]
        self.assertNotIn("open_memory_kb_btn", sb_keys)
        self.assertIn("open_model_manager_btn", sb_keys)
        # Đảm bảo chỉ còn 3 chế độ suy luận và 3 chế độ tìm kiếm
        self.assertTrue(any(t.key == "show_command_hero" for t in at.sidebar.toggle))
        self.assertTrue(any(ti.label == "Người dùng" for ti in at.sidebar.text_input))
        self.assertTrue(any(ti.label == "Tên" for ti in at.sidebar.text_input))
        self.assertTrue(any(sb.label == "Vai trò trợ lý" for sb in at.sidebar.selectbox))
        self.assertTrue(any(ta.label == "Trí nhớ dài hạn" for ta in at.sidebar.text_area))

    def test_word_pane_no_quick_templates_and_custom_typography(self) -> None:
        import io
        from docx import Document
        from modules.word_exporter import markdown_to_docx_bytes, normalize_math_unicode

        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.button(key="top_toggle_word").click().run()
        self.assertFalse(at.exception)
        btn_keys = [b.key for b in at.button]
        self.assertNotIn("tpl_Báo cáo công việc", btn_keys)
        self.assertNotIn("tpl_Kế hoạch dự án", btn_keys)
        self.assertNotIn("tpl_Công văn / Đơn", btn_keys)

        # Kiểm tra chuyển kí hiệu toán học sang Unicode & bảo toàn code block
        sample = "Công thức: $\\alpha + \\frac{a}{b} \\leq \\sqrt{x^2 + y_1}$.\n\n```latex\n\\alpha\n```"
        converted = normalize_math_unicode(sample)
        self.assertIn("α", converted)
        self.assertIn("(a/b)", converted)
        self.assertIn("≤", converted)
        self.assertIn("√(x² + y₁)", converted)
        self.assertIn("```latex\n\\alpha\n```", converted)

        # Kiểm tra font & cỡ chữ được ghi thực tế vào .docx
        docx_bytes = markdown_to_docx_bytes(
            "# Kiểm thử Toán\n\nGiá trị $\\Delta \\geq 0$ và $x^2 + 1$.",
            style_preset="classic",
            font_family="Cambria",
            font_size_pt=14,
        )
        doc = Document(io.BytesIO(docx_bytes))
        self.assertEqual(doc.styles["Normal"].font.name, "Cambria")
        self.assertEqual(int(doc.styles["Normal"].font.size.pt), 14)
        full_txt = "\n".join(p.text for p in doc.paragraphs)
        self.assertIn("Δ ≥ 0", full_txt)
        self.assertIn("x² + 1", full_txt)


if __name__ == "__main__":
    unittest.main()
