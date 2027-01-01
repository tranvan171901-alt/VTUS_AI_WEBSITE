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
            use_omml=False,
        )
        doc = Document(io.BytesIO(docx_bytes))
        self.assertEqual(doc.styles["Normal"].font.name, "Cambria")
        self.assertEqual(int(doc.styles["Normal"].font.size.pt), 14)
        full_txt = "\n".join(p.text for p in doc.paragraphs)
        self.assertIn("Δ ≥ 0", full_txt)
        self.assertIn("x² + 1", full_txt)

    def test_word_sanitize_latex_underline_spellcheck_and_cleanup(self) -> None:
        import io
        from docx import Document
        from modules.word_exporter import (
            markdown_to_docx_bytes,
            markdown_to_preview_html,
            sanitize_text_for_docx,
        )

        dirty = (
            "Nội dung\x07 có <br>dòng mới, H<sub>2</sub>O, x<sup>2</sup>, "
            "<u>gạch chân</u>, $$\\\\frac{a}{b} + \\\\sqrt[3]{8} \\\\in \\\\mathbb{R}$$, "
            "và $$một dấu thừa\n```python\nraw = '<br> \\\\alpha'\n```"
        )
        cleaned = sanitize_text_for_docx(dirty)
        prose_part = cleaned.split("```", 1)[0]
        self.assertNotIn("\x07", prose_part)
        self.assertNotIn("<br>", prose_part)
        self.assertIn("H₂O", prose_part)
        self.assertIn("x²", prose_part)
        self.assertIn("<u>gạch chân</u>", prose_part)
        self.assertIn("(a/b)", prose_part)
        self.assertIn("(3)√(8)", prose_part)
        self.assertIn("∈ ℝ", prose_part)
        self.assertNotIn("$$", prose_part)
        self.assertIn("raw = '<br> \\\\alpha'", cleaned)

        # Kiểm tra gạch chân thực tế trong .docx
        docx_bytes = markdown_to_docx_bytes("Đoạn có <u>từ gạch chân</u> nhé.")
        doc = Document(io.BytesIO(docx_bytes))
        self.assertTrue(any(r.underline and "từ gạch chân" in r.text for p in doc.paragraphs for r in p.runs))

        # spellcheck="false" trong cả preview HTML lẫn live A4 editor
        pv_html = markdown_to_preview_html("# Tiêu đề\n\nNội dung kiểm tra.")
        self.assertIn('<body spellcheck="false">', pv_html)
        root = Path(__file__).resolve().parent.parent
        editor_src = (root / "modules" / "word_editor_v2.py").read_text(encoding="utf-8")
        self.assertIn('spellcheck="false"', editor_src)
        self.assertIn('data-cmd="undo"', editor_src)

        # Xác nhận đã dọn trùng lặp backup & dead code & nâng cấp requirements ddgs
        shared_src = (root / "modules" / "shared_store.py").read_text(encoding="utf-8")
        self.assertEqual(shared_src.count("_BACKUP_TARGETS: tuple"), 1)
        self.assertEqual(shared_src.count("def export_backup_zip"), 1)
        self.assertEqual(shared_src.count("def restore_backup_zip"), 1)
        app_src = (root / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("_open_memory_knowledge_dialog", app_src)
        self.assertNotIn("WORD_QUICK_TEMPLATES", app_src)
        self.assertNotIn("ALL_SUGGESTIONS", app_src)
        req_src = (root / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn("ddgs", req_src)
        self.assertNotIn("duckduckgo-search", req_src)

    def test_txt_title_cleanup_and_export_bytes(self) -> None:
        from modules import doc_generator, shared_store

        self.assertEqual(shared_store.clean_session_title(".txt"), "Cuộc trò chuyện mới")
        self.assertEqual(shared_store.clean_session_title(".txt Báo cáo tuần"), "Báo cáo tuần")
        self.assertEqual(shared_store.clean_session_title(".txt: Ghi chú học tập"), "Ghi chú học tập")
        self.assertEqual(shared_store.clean_session_title("ke_hoach.txt"), "ke_hoach")
        self.assertEqual(shared_store.clean_session_title("Viết file .txt kế hoạch"), "Viết file kế hoạch")

        raw_md = "# Kế hoạch tuần\n\n**Mục tiêu:** Hoàn thành bài.\n\n- Đọc [tài liệu](https://example.com)\n- `chay_test.py`"
        txt_bytes = doc_generator.create_txt_bytes(raw_md, title="")
        txt = txt_bytes.decode("utf-8")
        self.assertIn("Kế hoạch tuần", txt)
        self.assertIn("Mục tiêu: Hoàn thành bài.", txt)
        self.assertIn("tài liệu (https://example.com)", txt)
        self.assertNotIn("**", txt)
        self.assertNotIn("# ", txt)
        self.assertNotIn("`", txt)

        app_src = (Path(__file__).resolve().parent.parent / "app.py").read_text(encoding="utf-8")
        self.assertIn("shared_store.clean_session_title", app_src)
        self.assertIn("wants_txt_export", app_src)
        self.assertIn('label="Tải .txt"', app_src)


if __name__ == "__main__":
    unittest.main()
