from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import time
import unittest
import zipfile

from docx import Document

from modules import doc_reader, knowledge_engine, memory_engine


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _build_minimal_pptx_bytes(slides: list[str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, txt in enumerate(slides, start=1):
            xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                "<p:cSld><p:spTree><p:sp><p:txBody><a:p><a:r>"
                f"<a:t>{txt}</a:t>"
                "</a:r></a:p></p:txBody></p:sp></p:spTree></p:cSld></p:sld>"
            )
            zf.writestr(f"ppt/slides/slide{idx}.xml", xml)
    return buf.getvalue()


class TestMemoryAndKnowledge(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._kb_db = Path(self._tmp.name) / "knowledge.db"
        self._mem_db = Path(self._tmp.name) / "memory.db"
        self._sess_dir = Path(self._tmp.name) / "sessions"
        self._sess_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pptx_and_docx_structured_extraction(self) -> None:
        pptx_bytes = _build_minimal_pptx_bytes(
            ["Kế hoạch ra mắt VTUS AI 2026", "Ngân sách hạ tầng và GPU miễn phí"]
        )
        pptx_res = doc_reader.extract_structured_sections(_FakeUpload("roadmap.pptx", pptx_bytes))
        self.assertTrue(pptx_res["ok"])
        self.assertEqual(len(pptx_res["sections"]), 2)
        self.assertEqual(pptx_res["sections"][0]["location"], "Slide 1")
        self.assertIn("VTUS AI 2026", pptx_res["text"])

        doc = Document()
        doc.add_heading("Kiến trúc hệ thống", level=1)
        doc.add_paragraph("Sử dụng Model Router đa nhà cung cấp.")
        doc_buf = io.BytesIO()
        doc.save(doc_buf)
        docx_res = doc_reader.extract_structured_sections(_FakeUpload("arch.docx", doc_buf.getvalue()))
        self.assertTrue(docx_res["ok"])
        self.assertIn("Model Router", docx_res["text"])

    def test_knowledge_engine_ingest_rag_citations_and_isolation(self) -> None:
        pptx_bytes = _build_minimal_pptx_bytes(
            [
                "Trang bìa: Dự án VTUS AI Multi-Model Platform",
                "Mục tiêu Q4: Đạt độ trễ phản hồi dưới 1.5 giây với Groq và Gemini Flash.",
            ]
        )
        res = knowledge_engine.ingest_uploaded_file(
            _FakeUpload("vtus_deck.pptx", pptx_bytes),
            user_key="alice",
            prefer_remote_embed=False,
            db_path=self._kb_db,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["chunk_count"], 2)

        # Trùng lặp cùng file hash không tạo thêm bản ghi
        dup = knowledge_engine.ingest_uploaded_file(
            _FakeUpload("vtus_deck.pptx", pptx_bytes),
            user_key="alice",
            prefer_remote_embed=False,
            db_path=self._kb_db,
        )
        self.assertTrue(dup["deduplicated"])

        q = knowledge_engine.query_knowledge(
            "Mục tiêu độ trễ Q4 với Groq là bao nhiêu?",
            user_key="alice",
            prefer_remote_embed=False,
            db_path=self._kb_db,
        )
        self.assertTrue(q["ok"])
        self.assertEqual(q["hits"][0]["filename"], "vtus_deck.pptx")
        self.assertEqual(q["hits"][0]["location"], "Slide 2")
        self.assertIn("[Tài liệu: vtus_deck.pptx · Slide 2", q["context_text"])

        # Phân quyền user_key: bob không thấy tài liệu của alice
        q_bob = knowledge_engine.query_knowledge(
            "Mục tiêu độ trễ Q4",
            user_key="bob",
            prefer_remote_embed=False,
            db_path=self._kb_db,
        )
        self.assertFalse(q_bob["ok"])

        self.assertTrue(knowledge_engine.delete_document(res["doc_id"], user_key="alice", db_path=self._kb_db))
        self.assertEqual(knowledge_engine.list_documents(user_key="alice", db_path=self._kb_db), [])

    def test_memory_engine_selective_gate_ttl_contradiction_and_projects(self) -> None:
        # Từ chối nhiễu & bí mật nhạy cảm
        noise = memory_engine.upsert_memory(content="ok", tier="long_term", db_path=self._mem_db)
        self.assertFalse(noise["ok"])
        self.assertEqual(noise["status"], "rejected_noise")

        secret = memory_engine.upsert_memory(
            content="Đây là khóa API của tôi: AIzaSyDummySecretValue1234567890",
            tier="long_term",
            db_path=self._mem_db,
        )
        self.assertFalse(secret["ok"])
        self.assertEqual(secret["status"], "rejected_sensitive")

        # Lưu thông tin hợp lệ + kiểm tra phát hiện mâu thuẫn
        first = memory_engine.upsert_memory(
            content="Tôi là kỹ sư phần mềm backend tại Hà Nội.",
            tier="long_term",
            user_key="alice",
            db_path=self._mem_db,
        )
        self.assertTrue(first["ok"])

        conflict = memory_engine.upsert_memory(
            content="Tôi là chuyên viên phân tích dữ liệu tại TP.HCM.",
            tier="long_term",
            user_key="alice",
            resolve_conflicts="ask",
            db_path=self._mem_db,
        )
        self.assertFalse(conflict["ok"])
        self.assertEqual(conflict["status"], "conflict")
        self.assertTrue(len(conflict["conflicts"]) >= 1)

        replaced = memory_engine.upsert_memory(
            content="Tôi là chuyên viên phân tích dữ liệu tại TP.HCM.",
            tier="long_term",
            user_key="alice",
            resolve_conflicts="replace",
            db_path=self._mem_db,
        )
        self.assertTrue(replaced["ok"])
        self.assertEqual(replaced["status"], "updated")
        mems = memory_engine.list_memories(user_key="alice", tier="long_term", db_path=self._mem_db)
        self.assertEqual(len(mems), 1)
        self.assertIn("phân tích dữ liệu", mems[0]["content"])

        # Short-term TTL tự hết hạn
        memory_engine.upsert_memory(
            content="Nhắc nhở ngắn hạn gửi báo cáo trước 17h hôm nay.",
            tier="short_term",
            user_key="alice",
            ttl_hours=0.00005,
            db_path=self._mem_db,
        )
        time.sleep(0.25)
        st_mems = memory_engine.list_memories(user_key="alice", tier="short_term", db_path=self._mem_db)
        self.assertEqual(st_mems, [])

        # Project memory
        proj = memory_engine.upsert_project(
            name="VTUS AI Platform",
            goal="Hoàn thiện Memory & RAG",
            status="active",
            progress_pct=50,
            user_key="alice",
            db_path=self._mem_db,
        )
        self.assertEqual(proj["progress_pct"], 50)
        ctx = memory_engine.build_memory_context(
            "phân tích dữ liệu",
            user_key="alice",
            working_context="Đang làm giai đoạn 3",
            db_path=self._mem_db,
        )
        self.assertIn("VTUS AI Platform", ctx)
        self.assertIn("phân tích dữ liệu", ctx)

    def test_search_chat_history(self) -> None:
        (self._sess_dir / "s1.json").write_text(
            json.dumps(
                {
                    "id": "s1",
                    "title": "Thiết kế SQLite RAG",
                    "updated_at": "2026-12-16T10:00:00",
                    "messages": [
                        {"role": "user", "content": "Hãy hướng dẫn triển khai Hybrid RAG bằng SQLite và cosine similarity."},
                        {"role": "assistant", "content": "Bạn có thể kết hợp vector cosine với BM25 trên bảng chunks."},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        hits = memory_engine.search_chat_history("Hybrid RAG SQLite", sessions_dir=self._sess_dir)
        self.assertTrue(len(hits) >= 1)
        self.assertEqual(hits[0]["session_id"], "s1")


if __name__ == "__main__":
    unittest.main()
