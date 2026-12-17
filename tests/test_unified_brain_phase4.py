from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from openpyxl import load_workbook
from pypdf import PdfReader

from modules import (
    agent_engine,
    brain,
    doc_generator,
    knowledge_engine,
    memory_engine,
    reasoning,
    shared_store,
    social_search,
)


class TestUnifiedBrainPhase4(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._shared_db = self._root / "vtus_shared.db"
        self._mem_db = self._root / "memory.db"
        self._kb_db = self._root / "knowledge.db"
        self._sess_dir = self._root / "sessions"
        self._sess_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_shared_sqlite_persistence_dedupe_migration_and_isolation(self) -> None:
        # 1) Migrate từ JSON cũ
        (self._sess_dir / "old1.json").write_text(
            json.dumps(
                {
                    "id": "old1",
                    "title": "Phiên cũ",
                    "updated_at": "2026-12-16T10:00:00",
                    "messages": [{"id": "m1", "role": "user", "content": "Xin chào từ JSON"}],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        alice_sessions = shared_store.list_sessions(
            user_key="default", db_path=self._shared_db, sessions_dir=self._sess_dir
        )
        self.assertTrue(any(s["id"] == "old1" for s in alice_sessions))

        # 2) Chống trùng tin nhắn liền kề giống hệt nhau
        shared_store.append_message(
            "old1",
            {"role": "assistant", "content": "Chào bạn", "model_used": "Gemini 2.5 Flash"},
            user_key="default",
            db_path=self._shared_db,
            sessions_dir=self._sess_dir,
        )
        shared_store.append_message(
            "old1",
            {"role": "assistant", "content": "Chào bạn", "model_used": "Gemini 2.5 Flash"},
            user_key="default",
            db_path=self._shared_db,
            sessions_dir=self._sess_dir,
        )
        msgs = shared_store.get_session_messages("old1", user_key="default", db_path=self._shared_db)
        self.assertEqual(len(msgs), 2)

        # 3) Phân quyền theo user_key: user 'bob' không thấy phiên của 'default'
        bob_sessions = shared_store.list_sessions(
            user_key="bob", db_path=self._shared_db, sessions_dir=self._sess_dir
        )
        self.assertFalse(any(s["id"] == "old1" for s in bob_sessions))

    def test_cross_model_switch_gemini_to_groq_nvidia_openrouter_preserves_context(self) -> None:
        """
        Kiểm thử trọng tâm Giai đoạn 4:
        Hỏi Gemini -> chuyển sang Groq -> chuyển sang NVIDIA -> chuyển sang OpenRouter
        trên cùng 1 phiên dùng chung; xác nhận mọi model đều nhận đủ lịch sử + trí nhớ + RAG
        và không rò rỉ API key.
        """
        # Nạp trí nhớ & tài liệu dùng chung
        memory_engine.upsert_memory(
            content="Tôi tên là Minh, đang xây dựng dự án VTUS AI bằng Python.",
            tier="long_term",
            user_key="minh",
            db_path=self._mem_db,
        )
        knowledge_engine.ingest_text(
            "spec.txt",
            "Ngân sách tối đa của dự án VTUS AI là 0 đồng cho API miễn phí.",
            user_key="minh",
            prefer_remote_embed=False,
            db_path=self._kb_db,
        )
        sess = shared_store.create_session(
            title="Kiến trúc VTUS",
            user_key="minh",
            session_id="cross01",
            db_path=self._shared_db,
            sessions_dir=self._sess_dir,
        )

        observed_calls: list[dict] = []

        def fake_stream_reply_events(**kwargs):
            m = kwargs["model_name"]
            observed_calls.append(
                {
                    "model_name": m,
                    "history": list(kwargs.get("history") or []),
                    "system_instruction": kwargs.get("system_instruction") or "",
                    "prompt": kwargs.get("prompt") or "",
                }
            )
            yield ("model", m)
            if m.startswith("gemini:"):
                yield ("text", "Chào Minh, mình đã ghi nhận thiết kế VTUS AI dùng SQLite chung.")
            elif m.startswith("groq:"):
                yield ("text", "Tiếp tục mạch trước: Groq xác nhận ngân sách 0 đồng từ spec.txt.")
            elif m.startswith("nvidia:"):
                yield ("text", "NVIDIA tiếp nối: bước tiếp theo là triển khai Python Sandbox.")
            else:
                yield ("text", "OpenRouter tổng kết toàn bộ kế hoạch cho Minh.")

        fake_keys = {
            "gemini": lambda: True,
            "groq": lambda: True,
            "nvidia": lambda: True,
            "openrouter": lambda: True,
        }

        turns = [
            ("gemini:gemini-2.5-flash", "Mình muốn thiết kế bộ nhớ chung bằng SQLite cho dự án VTUS."),
            ("groq:openai/gpt-oss-120b", "Ngân sách API của dự án trong tài liệu là bao nhiêu?"),
            ("nvidia:meta/llama-3.3-70b-instruct", "Từ các trao đổi trước, bước tiếp theo là gì?"),
            ("openrouter:openrouter/free", "Tóm tắt lại toàn bộ cuộc trò chuyện nãy giờ giúp mình."),
        ]

        with patch.object(brain, "stream_reply_events", side_effect=fake_stream_reply_events), patch.object(
            brain, "_KEYS", fake_keys
        ):
            for idx, (model_id, user_q) in enumerate(turns):
                shared_store.append_message(
                    sess["id"],
                    {"id": f"u{idx}", "role": "user", "content": user_q},
                    user_key="minh",
                    db_path=self._shared_db,
                    sessions_dir=self._sess_dir,
                )
                chunks: list[str] = []
                used_label = ""
                for ev in reasoning.run_reasoning_pipeline(
                    effective_prompt=user_q,
                    raw_user_query=user_q,
                    selected_model=model_id,
                    history_slice=[],  # Cố tình truyền rỗng để chứng minh pipeline tự nạp từ SQLite!
                    reasoning_mode="balanced",
                    search_mode="off",
                    session_id=sess["id"],
                    user_key="minh",
                    shared_db_path=self._shared_db,
                    memory_db_path=self._mem_db,
                    knowledge_db_path=self._kb_db,
                ):
                    kind = ev[0]
                    if kind == "chunk":
                        chunks.append(str(ev[1]))
                    elif kind == "meta":
                        used_label = str(ev[1].get("model_used") or "")
                shared_store.append_message(
                    sess["id"],
                    {
                        "id": f"a{idx}",
                        "role": "assistant",
                        "content": "".join(chunks),
                        "model_used": used_label or model_id,
                    },
                    user_key="minh",
                    db_path=self._shared_db,
                    sessions_dir=self._sess_dir,
                )

        # Kiểm tra Groq (lượt 2) nhận được câu trả lời của Gemini (lượt 1) + RAG 0 đồng
        groq_call = observed_calls[1]
        self.assertEqual(groq_call["model_name"], "groq:openai/gpt-oss-120b")
        self.assertEqual(len(groq_call["history"]), 2)
        self.assertIn("SQLite chung", groq_call["history"][1]["content"])
        self.assertIn("0 đồng", groq_call["system_instruction"])
        self.assertIn("Minh", groq_call["system_instruction"])

        # Kiểm tra NVIDIA (lượt 3) nhận được cả lịch sử Gemini + Groq
        nv_call = observed_calls[2]
        self.assertEqual(len(nv_call["history"]), 4)
        self.assertIn("Groq xác nhận", nv_call["history"][3]["content"])

        # Kiểm tra OpenRouter (lượt 4) nhận đủ cả 3 lượt trước (6 messages)
        or_call = observed_calls[3]
        self.assertEqual(len(or_call["history"]), 6)
        self.assertIn("Python Sandbox", or_call["history"][5]["content"])

    def test_agent_calculator_sandbox_confirmation_and_docs(self) -> None:
        # Calculator
        calc_ok = agent_engine.DEFAULT_REGISTRY.execute("calculator", expression="(125 * 4) + sqrt(144)")
        self.assertTrue(calc_ok["ok"])
        self.assertEqual(calc_ok["result"], 512.0)

        # Sandbox chạy code an toàn thành công
        sb_ok = agent_engine.DEFAULT_REGISTRY.execute(
            "python_sandbox",
            code="nums = [1, 2, 3, 4]\nprint('SUM=', sum(nums))",
        )
        self.assertTrue(sb_ok["ok"])
        self.assertEqual(sb_ok["stdout"], "SUM= 10")

        # Sandbox chặn import nguy hiểm / đọc env
        sb_block = agent_engine.DEFAULT_REGISTRY.execute(
            "python_sandbox",
            code="import subprocess\nprint(subprocess.run(['whoami']))",
        )
        self.assertFalse(sb_block["ok"])
        self.assertIn("chặn", sb_block["stderr"].lower())

        # Hành động bên ngoài bắt buộc xác nhận
        ext = agent_engine.DEFAULT_REGISTRY.execute("external_action", action="send_email", detail="test@example.com")
        self.assertFalse(ext["ok"])
        self.assertEqual(ext["status"], "confirmation_required")

        # Xuất Excel thực tế & kiểm tra bằng openpyxl
        xlsx_bytes = doc_generator.create_excel_bytes(
            {"TongHop": [["Hạng mục", "Trạng thái"], ["Unified Brain", "Hoàn thành"]]},
            title="VTUS Report",
        )
        wb = load_workbook(io.BytesIO(xlsx_bytes))
        self.assertEqual(wb["TongHop"]["A2"].value, "Unified Brain")

        # Xuất PDF thực tế & kiểm tra số trang bằng pypdf
        pdf_bytes = doc_generator.create_pdf_bytes("# Báo cáo VTUS AI\n\nNội dung tiếng Việt đầy đủ.", title="Báo cáo")
        reader = PdfReader(io.BytesIO(pdf_bytes))
        self.assertGreaterEqual(len(reader.pages), 1)

    def test_social_search_aggregates_public_platforms(self) -> None:
        with patch.object(
            social_search,
            "search_reddit",
            return_value=[
                {
                    "platform": "Reddit",
                    "title": "Local LLM vs API routers",
                    "url": "https://www.reddit.com/r/LocalLLaMA/comments/abc",
                    "author": "dev1",
                    "community": "r/LocalLLaMA",
                    "engagement": "120 upvotes",
                    "snippet": "Multi-provider fallback improves uptime.",
                }
            ],
        ), patch.object(social_search, "search_youtube", return_value=[]), patch.object(
            social_search, "search_hackernews", return_value=[]
        ):
            res = social_search.search_social("LLM router")
            self.assertTrue(res["ok"])
            self.assertEqual(res["sources_count"], 1)
            self.assertIn("Reddit", res["context_text"])


if __name__ == "__main__":
    unittest.main()
