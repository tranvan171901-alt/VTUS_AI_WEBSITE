from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modules import brain, brain_engine, model_router, reasoning


class TestRouterAndBrainEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_reg = model_router.REGISTRY_FILE
        self._orig_met = model_router.METRICS_FILE
        model_router.REGISTRY_FILE = Path(self._tmp.name) / "model_registry.json"
        model_router.METRICS_FILE = Path(self._tmp.name) / "router_metrics.json"

    def tearDown(self) -> None:
        model_router.REGISTRY_FILE = self._orig_reg
        model_router.METRICS_FILE = self._orig_met
        self._tmp.cleanup()

    def test_task_classification_distinguishes_intents(self) -> None:
        coding = model_router.classify_task("Hãy viết hàm Python tối ưu giải thuật Dijkstra và debug lỗi")
        self.assertEqual(coding.task_type, "coding")

        prod = model_router.classify_task("Soạn file Word báo cáo tổng kết dự án có bảng tiến độ", is_word_request=True)
        self.assertEqual(prod.task_type, "product_creation")

        qa = model_router.classify_task("Xin chào")
        self.assertEqual(qa.task_type, "general_qa")
        self.assertEqual(qa.recommended_mode, "fast")

        img = model_router.classify_task("Đọc ảnh này", has_media=True, has_image=True)
        self.assertEqual(img.task_type, "multimodal_vision")

    def test_registry_upsert_toggle_and_metrics(self) -> None:
        added = model_router.upsert_model(
            provider="groq",
            model="llama-3.1-8b-instant",
            label="Groq Llama 3.1 8B",
            tier="fast",
            capabilities=["chat", "coding"],
            speed_score=9,
            quality_score=7,
        )
        self.assertEqual(added["id"], "groq:llama-3.1-8b-instant")
        self.assertTrue(model_router.set_model_enabled("groq:llama-3.1-8b-instant", False))
        opts = model_router.get_model_options()
        self.assertNotIn("groq:llama-3.1-8b-instant", opts.values())

        model_router.record_call_result(
            "groq:llama-3.1-8b-instant",
            "groq",
            ok=True,
            latency_ms=420.0,
            ttft_ms=110.0,
            prompt_tokens=100,
            completion_tokens=200,
        )
        rows = model_router.get_model_metrics()
        row = next(r for r in rows if r["id"] == "groq:llama-3.1-8b-instant")
        self.assertEqual(row["requests"], 1)
        self.assertEqual(row["total_tokens"], 300)
        self.assertEqual(row["success_rate"], 100.0)

    def test_select_candidates_respects_media_and_cooldown(self) -> None:
        fake_keys = {"gemini": lambda: True, "groq": lambda: True, "nvidia": lambda: True, "openrouter": lambda: True}
        task_img = model_router.classify_task("Phân tích biểu đồ trong ảnh", has_media=True, has_image=True)
        cands = model_router.select_candidates(
            primary="auto:smart",
            task=task_img,
            media_parts=[{"type": "inline_data", "mime_type": "image/png", "data": "abc"}],
            key_checkers=fake_keys,
        )
        # Chỉ model hỗ trợ vision mới xuất hiện
        self.assertTrue(all(c.startswith(("gemini:", "openrouter:")) for c in cands))
        self.assertTrue(cands[0].startswith("gemini:"))

    def test_brain_engine_validation_and_recovery_pipeline(self) -> None:
        calls: list[str] = []

        def fake_stream_reply_events(**kwargs):
            m = kwargs.get("model_name", "")
            calls.append(m)
            if len(calls) == 1:
                yield ("model", "groq:openai/gpt-oss-20b")
                yield ("text", "Tôi không thể tạo file Word trực tiếp.")
            else:
                yield ("model", "gemini:gemini-2.5-flash")
                yield (
                    "text",
                    "# Báo cáo tổng kết dự án\n\n## 1. Tóm tắt\nDự án hoàn thành 100% các mốc quan trọng.\n\n"
                    "## 2. Kết quả chi tiết\n- Hoàn thành API đa mô hình.\n- Đạt mục tiêu kiểm thử tự động toàn hệ thống.",
                )

        fake_keys = {"gemini": lambda: True, "groq": lambda: True, "nvidia": lambda: False, "openrouter": lambda: False}
        with patch.object(brain, "stream_reply_events", side_effect=fake_stream_reply_events), patch.object(
            brain, "_KEYS", fake_keys
        ):
            events = list(
                reasoning.run_reasoning_pipeline(
                    effective_prompt="Soạn file Word báo cáo tổng kết dự án",
                    raw_user_query="Soạn file Word báo cáo tổng kết dự án",
                    selected_model="auto:smart",
                    history_slice=[],
                    reasoning_mode="balanced",
                    search_mode="off",
                    is_word_mode=True,
                )
            )
        kinds = [e[0] for e in events]
        self.assertIn("step_done", kinds)
        self.assertEqual(len(calls), 2)
        joined = "".join(str(e[1]) for e in events if e[0] == "chunk")
        self.assertIn("# Báo cáo tổng kết dự án", joined)


if __name__ == "__main__":
    unittest.main()
