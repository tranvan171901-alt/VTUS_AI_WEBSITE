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

    def test_app_opens_memory_and_knowledge_dialog_cleanly(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.sidebar.button(key="open_memory_kb_btn").click().run()
        self.assertFalse(at.exception)

    def test_word_pane_toggle_and_template(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        at.button(key="top_toggle_word").click().run()
        self.assertFalse(at.exception)
        at.button(key="tpl_Báo cáo công việc").click().run()
        self.assertFalse(at.exception)


if __name__ == "__main__":
    unittest.main()
