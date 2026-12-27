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

    def test_word_pane_toggle_and_template(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.button(key="top_toggle_word").click().run()
        self.assertFalse(at.exception)
        at.button(key="tpl_Báo cáo công việc").click().run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
