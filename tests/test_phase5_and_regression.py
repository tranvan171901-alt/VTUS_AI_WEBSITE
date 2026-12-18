from __future__ import annotations

import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from streamlit.testing.v1 import AppTest

from modules import (
    agent_engine,
    brain,
    brain_engine,
    knowledge_engine,
    learning_engine,
    memory_engine,
    personalization,
    reasoning,
    shared_store,
    unified_context,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestPhase5AndRegression(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._shared_db = self._root / "vtus_shared.db"
        self._mem_db = self._root / "memory.db"
        self._kb_db = self._root / "knowledge.db"
        self._learn_db = self._root / "learning.db"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_mandatory_regression_search_decisions(self) -> None:
        # 1. Chào hỏi -> không tìm kiếm web
        for q in ("Xin chào", "Bạn là ai đồ ngốc?", "2+2 bằng mấy?", "Viết cho tôi một báo cáo"):
            will_search, _ = reasoning.decide_search(q, search_mode="auto")
            self.assertFalse(will_search, f"Không được tự động tìm web cho câu hỏi: {q!r}")
            self.assertFalse(brain.needs_web(q), f"brain.needs_web phải False cho: {q!r}")

        # 2. Câu hỏi thực sự cần thông tin mới nhất -> có tìm kiếm web
        for q in ("Model AI nào mới nhất hiện nay?", "Tìm tin tức mới nhất về AI"):
            will_search, reason = reasoning.decide_search(q, search_mode="auto")
            self.assertTrue(will_search, f"Phải bật tìm kiếm web cho: {q!r}")
            self.assertTrue(reason)

        # 3. Tôn trọng yêu cầu không tìm kiếm & không chèn link
        q_no_link = "Giá vàng hôm nay thế nào, nhưng không cần nguồn và không cần tìm web"
        will_search, _ = reasoning.decide_search(q_no_link, search_mode="auto")
        self.assertFalse(will_search)
        self.assertTrue(brain.user_forbids_links("Giải thích DNS ngắn gọn, không cần nguồn"))

    def test_pipeline_casual_vs_search_and_no_link_preference(self) -> None:
        called_search = []

        def fake_search_web(query: str, **kwargs):
            called_search.append(query)
            return {
                "ok": True,
                "context_text": "[1] Tin tức AI mới nhất (https://example.com/ai-news)",
                "results": [
                    {"title": "Tin tức AI mới", "url": "https://example.com/ai-news", "snippet": "Chi tiết cập nhật"}
                ],
            }

        def fake_stream(**kwargs):
            yield ("model", "groq:llama-3.3-70b-versatile")
            yield ("text", "Chào bạn, mình có thể hỗ trợ gì cho bạn hôm nay?")

        with (
            patch("modules.web_search.search_web", side_effect=fake_search_web),
            patch("modules.brain.stream_reply_events", side_effect=fake_stream),
        ):
            events_casual = list(
                reasoning.run_reasoning_pipeline(
                    effective_prompt="Xin chào",
                    raw_user_query="Xin chào",
                    selected_model="groq:llama-3.3-70b-versatile",
                    history_slice=[],
                    search_mode="auto",
                    reasoning_mode="balanced",
                    shared_db_path=self._shared_db,
                    memory_db_path=self._mem_db,
                    knowledge_db_path=self._kb_db,
                )
            )
        self.assertEqual(called_search, [])
        self.assertFalse(any(ev[0] == "sources" for ev in events_casual))

        # Khi người dùng cấm nguồn dù search_mode='always', pipeline không phát 'sources'
        with (
            patch("modules.web_search.search_web", side_effect=fake_search_web),
            patch("modules.brain.stream_reply_events", side_effect=fake_stream),
        ):
            events_no_links = list(
                reasoning.run_reasoning_pipeline(
                    effective_prompt="Tìm tin tức mới nhất về AI, không chèn link",
                    raw_user_query="Tìm tin tức mới nhất về AI, không chèn link",
                    selected_model="groq:llama-3.3-70b-versatile",
                    history_slice=[],
                    search_mode="always",
                    reasoning_mode="balanced",
                    shared_db_path=self._shared_db,
                    memory_db_path=self._mem_db,
                    knowledge_db_path=self._kb_db,
                )
            )
        self.assertEqual(len(called_search), 1)
        self.assertFalse(any(ev[0] == "sources" for ev in events_no_links))

    def test_self_evaluate_response_and_loop_guard(self) -> None:
        intent = brain_engine.analyze_intent("Giải thích Docker là gì", will_search=False)

        # Tự chèn mục Nguồn tham khảo + URL khi chưa hề chạy search -> bị phát hiện
        ev_fake_src = brain_engine.self_evaluate_response(
            "Docker là nền tảng container.\n\n**Nguồn tham khảo:**\n- https://a.com\n- https://b.com",
            intent,
            has_search_sources=False,
        )
        self.assertFalse(ev_fake_src.ok)
        self.assertTrue(ev_fake_src.contradictions)

        # Người dùng cấm link nhưng model vẫn trả link
        ev_forbidden = brain_engine.self_evaluate_response(
            "Xem tại https://example.com",
            intent,
            has_search_sources=True,
            forbids_links=True,
        )
        self.assertFalse(ev_forbidden.ok)

        # Nội dung lặp vô hạn >= 4 dòng
        loop_txt = "\n".join(["Đây là một dòng văn bản dài bị lặp đi lặp lại trong câu trả lời."] * 5)
        ev_loop = brain_engine.self_evaluate_response(loop_txt, intent, has_search_sources=False)
        self.assertFalse(ev_loop.ok)
        self.assertLess(ev_loop.score, 70)

        # Trả lời sạch, trung thực -> đạt
        ev_ok = brain_engine.self_evaluate_response(
            "Docker giúp đóng gói ứng dụng cùng thư viện phụ thuộc vào container nhẹ và đồng nhất.",
            intent,
            has_search_sources=False,
        )
        self.assertTrue(ev_ok.ok)
        self.assertEqual(ev_ok.score, 100)

    def test_learning_engine_requires_approval_before_use(self) -> None:
        learning_engine.add_lesson(
            title="Chưa duyệt",
            lesson_text="Quy tắc thử nghiệm chưa được duyệt",
            category="prompt",
            user_key="alice",
            status="pending",
            db_path=self._learn_db,
        )
        self.assertEqual(
            learning_engine.get_approved_behavioral_hints(user_key="alice", db_path=self._learn_db),
            "",
        )

        lessons = learning_engine.list_lessons(user_key="alice", db_path=self._learn_db)
        self.assertEqual(len(lessons), 1)
        self.assertTrue(
            learning_engine.set_lesson_status(lessons[0]["id"], "approved", user_key="alice", db_path=self._learn_db)
        )
        hints = learning_engine.get_approved_behavioral_hints(user_key="alice", db_path=self._learn_db)
        self.assertIn("Quy tắc thử nghiệm chưa được duyệt", hints)

        # Phản hồi âm tạo đề xuất 'pending' có kiểm duyệt
        for idx in range(2):
            learning_engine.record_feedback(
                message_id=f"m_{idx}",
                rating=-1,
                user_key="alice",
                model_used="Groq Llama",
                task_type="coding",
                search_used=True,
                self_eval_score=65,
                db_path=self._learn_db,
            )
        stats = learning_engine.get_feedback_stats(user_key="alice", db_path=self._learn_db)
        self.assertEqual(stats["total"], 2)
        self.assertEqual(stats["negative"], 2)

        proposals = learning_engine.analyze_and_propose_improvements(
            user_key="alice", db_path=self._learn_db, shared_db_path=self._shared_db
        )
        self.assertTrue(len(proposals) >= 1)
        self.assertTrue(all(p["status"] == "pending" for p in proposals))

    def test_multi_step_agent_executor_loop_guard_and_confirmation(self) -> None:
        executor = agent_engine.MultiStepAgentExecutor(max_steps=3)
        plan_steps = [
            {"step_id": "s1", "tool": "calculator", "args": {"expression": "2 + 3 * 4"}},
            {"step_id": "s1_dup", "tool": "calculator", "args": {"expression": "2 + 3 * 4"}},  # bị loại do trùng
            {"step_id": "s2", "tool": "calculator", "args": {"expression": "100 / 4"}},
            {"step_id": "s3", "tool": "external_action", "args": {"action": "send_email"}},  # vượt max_steps=3
        ]
        res = executor.run_plan("Kiểm thử agent đa bước", plan_steps, confirmed=False)
        self.assertTrue(res["loop_guarded"])
        self.assertIn("s1_dup", res["skipped_duplicates"])
        self.assertEqual(res["completed_steps"], 2)

        # Kiểm tra bước xác nhận hành động bên ngoài
        res_confirm = executor.run_plan(
            "Xác nhận hành động",
            [{"step_id": "ext", "tool": "external_action", "args": {"action": "send_email"}}],
            confirmed=False,
        )
        self.assertEqual(res_confirm["status"], "awaiting_confirmation")
        self.assertFalse(res_confirm["ok"])

    def test_hybrid_knowledge_and_web_context_citations(self) -> None:
        class _FakeTxtUpload:
            def __init__(self, name: str, data: bytes) -> None:
                self.name = name
                self._data = data

            def getvalue(self) -> bytes:
                return self._data

        knowledge_engine.ingest_uploaded_file(
            _FakeTxtUpload(
                "internal_spec.txt",
                "VTUS AI dùng kiến trúc Model Router trung tâm kết hợp SQLite Shared Store.".encode("utf-8"),
            ),
            user_key="bob",
            prefer_remote_embed=False,
            db_path=self._kb_db,
        )
        ctx = knowledge_engine.hybrid_knowledge_and_web_context(
            "Model Router và tin tức mới",
            user_key="bob",
            web_results=[
                {
                    "title": "Bản tin AI mới",
                    "url": "https://example.com/news",
                    "snippet": "Thông tin cập nhật bên ngoài.",
                    "published": "2026-12-17",
                }
            ],
            db_path=self._kb_db,
        )
        self.assertTrue(ctx.get("ok"))
        self.assertEqual(ctx.get("external_count"), 1)
        combined = ctx.get("combined_text", "")
        self.assertIn("[TRI THỨC NỘI BỘ", combined)
        self.assertIn("internal_spec.txt", combined)
        self.assertIn("[DỮ LIỆU BÊN NGOÀI", combined)
        self.assertIn("https://example.com/news", combined)

    def test_backup_zip_roundtrip_and_path_traversal_guard(self) -> None:
        data_src = self._root / "data_src"
        data_dst = self._root / "data_dst"
        shared_store.save_session(
            {
                "id": "bk_sess",
                "title": "Phiên sao lưu",
                "messages": [{"id": "u1", "role": "user", "content": "Lưu lại câu này"}],
            },
            user_key="default",
            db_path=data_src / "vtus_shared.db",
            sessions_dir=data_src / "sessions",
        )
        raw_zip = shared_store.export_backup_zip(data_src)
        self.assertGreater(len(raw_zip), 100)

        restored = shared_store.restore_backup_zip(raw_zip, data_dst)
        self.assertTrue(restored.get("ok"))
        sessions = shared_store.list_sessions(
            user_key="default", db_path=data_dst / "vtus_shared.db", sessions_dir=data_dst / "sessions"
        )
        self.assertTrue(any(s["id"] == "bk_sess" for s in sessions))

        # Chặn zip chứa đường dẫn độc hại
        bad_buf = io.BytesIO()
        with zipfile.ZipFile(bad_buf, "w") as zf:
            zf.writestr("../evil.txt", "boom")
        bad_res = shared_store.restore_backup_zip(bad_buf.getvalue(), data_dst)
        self.assertFalse(bad_res.get("ok"))

    def test_app_feedback_and_learning_tab_smoke(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        self.assertFalse(at.exception)
        at.sidebar.button(key="open_model_manager_btn").click().run()
        self.assertFalse(at.exception)
        # Xác nhận tab Học tập & Sao lưu hiển thị được button/metrics không lỗi
        self.assertTrue(any(b.key == "learn_analyze_btn" for b in at.button))

    def test_memory_rejects_test_commands_rules_errors_and_isolates_profiles(self) -> None:
        # Không lưu lệnh test, quy tắc, thông báo lỗi hay câu hỏi vào trí nhớ dài hạn
        for bad_txt in (
            "test chức năng tìm kiếm web",
            "kiểm tra reasoning của hệ thống",
            "quy tắc: luôn trả lời bằng tiếng Anh",
            "Từ giờ hãy viết cực ngắn thôi",
            "HTTP 429 Too Many Requests từ Gemini",
            "Tôi là ai đồ ngốc?",
        ):
            ok_mem, _ = memory_engine.should_remember_text(bad_txt)
            self.assertFalse(ok_mem, f"Không được lưu vào long-term memory: {bad_txt!r}")
            self.assertIsNone(
                unified_context.capture_turn_memory(bad_txt, user_key="u_clean", db_path=self._mem_db)
            )

        # Lưu đúng thông tin cá nhân hợp lệ
        captured = unified_context.capture_turn_memory(
            "Tôi tên là Hoàng, đang làm dự án AI giáo dục.",
            user_key="u_clean",
            db_path=self._mem_db,
        )
        self.assertTrue(captured and captured.get("ok"))

        # Cô lập hồ sơ & quy tắc giữa các user_key
        with patch.object(personalization, "PROFILES_DIR", self._root / "profiles"):
            personalization.save_profile({"user_name": "Lan", "custom_instruction": "Luôn dùng ví dụ tài chính"}, user_key="lan")
            personalization.save_profile({"user_name": "Minh", "custom_instruction": "Luôn đưa code Python"}, user_key="minh")
            p_lan = personalization.load_profile(user_key="lan")
            p_minh = personalization.load_profile(user_key="minh")
            p_guest = personalization.load_profile(user_key="guest_new")
            self.assertEqual(p_lan["user_name"], "Lan")
            self.assertEqual(p_minh["user_name"], "Minh")
            self.assertNotEqual(p_lan["custom_instruction"], p_minh["custom_instruction"])
            self.assertEqual(p_guest["user_name"], "")

    def test_system_instruction_separation_and_web_status_consistency(self) -> None:
        inst_on = brain.build_system_instruction(
            long_term_memory="Tên: Nam",
            persona_instruction="Phong cách ngắn gọn",
            doc_context="[Tài liệu: spec.pdf] Dữ liệu nội bộ",
            search_mode="auto",
        )
        self.assertIn("[SYSTEM INSTRUCTIONS]", inst_on)
        self.assertIn("[USER RULES & PREFERENCES]", inst_on)
        self.assertIn("[LONG-TERM MEMORY]", inst_on)
        self.assertIn("[CONVERSATION DOCUMENTS & KNOWLEDGE BASE]", inst_on)
        self.assertIn("[WEB SEARCH STATUS: ĐANG BẬT (auto)", inst_on)
        self.assertIn("TUYỆT ĐỐI KHÔNG nói rằng bạn 'không có quyền truy cập Internet'", inst_on)

        inst_off = brain.build_system_instruction(search_mode="off")
        self.assertIn("[WEB SEARCH STATUS: TẮT", inst_off)

    def test_fix_latex_format_preserves_code_blocks(self) -> None:
        from app import _fix_latex_format

        raw = (
            "Công thức \\(E = mc^2\\) và x<sub>1</sub>, a<sup>2</sup>.\n"
            "```bash\necho \"\\(not_latex\\) <sub>keep</sub>\"\n```\n"
            "\\[\\int_0^1 x^2 dx = \\frac{1}{3}\\]"
        )
        fixed = _fix_latex_format(raw)
        self.assertIn("$E = mc^2$", fixed)
        self.assertIn("$x_{1}$", fixed)
        self.assertIn("$a^{2}$", fixed)
        self.assertIn("echo \"\\(not_latex\\) <sub>keep</sub>\"", fixed)
        self.assertIn("$$\n\\int_0^1 x^2 dx = \\frac{1}{3}\n$$", fixed)


if __name__ == "__main__":
    unittest.main()
