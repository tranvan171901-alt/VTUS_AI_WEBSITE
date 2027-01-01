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

    def test_strict_manual_model_never_switches_or_recovers_to_other_model(self) -> None:
        fake_keys = {"gemini": lambda: True, "groq": lambda: True, "nvidia": lambda: True, "openrouter": lambda: True}
        task = model_router.classify_task("tin tức AI mới nhất hôm nay")
        strict_cands = model_router.select_candidates(
            primary="groq:openai/gpt-oss-120b",
            task=task,
            want_web=True,
            key_checkers=fake_keys,
            strict_manual=True,
        )
        self.assertEqual(strict_cands, ["groq:openai/gpt-oss-120b"])

        # Khi chọn thủ công model Groq và model đó lỗi -> KHÔNG tự nhảy sang Gemini/NVIDIA/OpenRouter
        tried_models: list[str] = []

        class FailingClient:
            def __init__(self, model: str, **kwargs):
                self.model = model
                self.last_usage = {}

            def stream_events(self, messages, use_grounding=False):
                tried_models.append(self.model)
                raise brain.LLMError("Model temporarily busy", status=500)

        with patch.object(brain, "_KEYS", fake_keys), patch.dict(
            brain._PROVIDERS,
            {"groq": (FailingClient, "openai/gpt-oss-120b")},
            clear=False,
        ):
            with self.assertRaises(RuntimeError) as ctx:
                list(
                    brain.stream_reply_events(
                        prompt="Kiểm tra chọn thủ công",
                        model_name="groq:openai/gpt-oss-120b",
                        allow_auto_web=False,
                    )
                )
        self.assertIn("không tự ý đổi model", str(ctx.exception))
        self.assertTrue(all(m == "openai/gpt-oss-120b" for m in tried_models))

        # Trong reasoning pipeline: chọn thủ công cũng KHÔNG gọi pick_recovery_model
        rec_calls: list[str] = []

        def fake_stream(**kwargs):
            rec_calls.append(kwargs.get("model_name", ""))
            yield ("model", kwargs.get("model_name", ""))
            yield ("text", "Câu trả lời ngắn.")

        with patch.object(brain, "stream_reply_events", side_effect=fake_stream), patch.object(
            brain, "_KEYS", fake_keys
        ), patch.object(brain_engine, "pick_recovery_model", return_value="gemini:gemini-2.5-flash"):
            list(
                reasoning.run_reasoning_pipeline(
                    effective_prompt="Soạn file Word báo cáo dài",
                    raw_user_query="Soạn file Word báo cáo dài",
                    selected_model="groq:openai/gpt-oss-120b",
                    history_slice=[],
                    reasoning_mode="balanced",
                    search_mode="off",
                    is_word_mode=True,
                )
            )
        self.assertEqual(rec_calls, ["groq:openai/gpt-oss-120b"])

    def test_legacy_nvidia_models_purged_and_live_search_upgraded(self) -> None:
        import json
        from modules import web_search

        # Ghi sẵn registry cũ có chứa 2 model NVIDIA đã thay thế + model cũ không custom + nhãn cũ -> phải tự động xóa & đồng bộ nhãn
        stale = [
            {"id": "nvidia:nvidia/nemotron-3-nano-30b-a3b", "provider": "nvidia", "model": "nvidia/nemotron-3-nano-30b-a3b", "label": "Old 1", "is_custom": False},
            {"id": "nvidia:meta/llama-3.3-70b-instruct", "provider": "nvidia", "model": "meta/llama-3.3-70b-instruct", "label": "Old 2", "is_custom": False},
            {"id": "nvidia:nvidia/nemotron-3.5-lightning-30b-a3b", "provider": "nvidia", "model": "nvidia/nemotron-3.5-lightning-30b-a3b", "label": "Old 3", "is_custom": True},
            {"id": "nvidia:nvidia/some-other-old-builtin", "provider": "nvidia", "model": "nvidia/some-other-old-builtin", "label": "Old 4", "is_custom": False},
            {"id": "nvidia:nvidia/nemotron-3.5-bolt-e4b", "provider": "nvidia", "model": "nvidia/nemotron-3.5-bolt-e4b", "label": "NV Nemotron Bolt 8B", "is_custom": False},
        ]
        model_router.REGISTRY_FILE.write_text(json.dumps(stale), encoding="utf-8")
        loaded = model_router.list_models()
        loaded_ids = [m["id"] for m in loaded]
        self.assertNotIn("nvidia:nvidia/nemotron-3-nano-30b-a3b", loaded_ids)
        self.assertNotIn("nvidia:meta/llama-3.3-70b-instruct", loaded_ids)
        self.assertNotIn("nvidia:nvidia/nemotron-3.5-lightning-30b-a3b", loaded_ids)
        self.assertNotIn("nvidia:nvidia/some-other-old-builtin", loaded_ids)
        self.assertIn("nvidia:nvidia/nemotron-3.5-bolt-e4b", loaded_ids)
        self.assertIn("nvidia:nvidia/llama-3.1-nemotron-70b-instruct", loaded_ids)
        bolt_entry = next(m for m in loaded if m["id"] == "nvidia:nvidia/nemotron-3.5-bolt-e4b")
        self.assertEqual(bolt_entry["label"], "NV Nemotron 3.5 Bolt E4B (Nhanh)")

        # Kiểm tra kích hoạt tìm kiếm thời sự, biến động, bóng đá
        for q in (
            "tỷ số MU tối qua",
            "lịch thi đấu bóng đá hôm nay",
            "bảng xếp hạng Ngoại hạng Anh",
            "biến động giá vàng SJC hôm nay",
            "tin nóng thời sự vừa xảy ra",
            "diễn biến chiến sự mới nhất",
        ):
            will, _ = reasoning.decide_search(q, search_mode="auto")
            self.assertTrue(will, f"Should trigger web search: {q}")

        # Không tìm kiếm khi chỉ chào hỏi
        will_hi, _ = reasoning.decide_search("Xin chào bạn nhé", search_mode="auto")
        self.assertFalse(will_hi)

        # Kiểm tra time range & mở rộng tên CLB bóng đá
        self.assertEqual(web_search.detect_time_range("tỷ số bóng đá tối qua"), "day")
        self.assertEqual(web_search.detect_time_range("biến động VN-Index tuần qua"), "week")
        self.assertIn("Manchester United", web_search._refine_query("lịch thi đấu MU hôm nay"))
        self.assertIn("đội tuyển Việt Nam", web_search._refine_query("kết quả trận ĐT VN"))

    def test_multi_key_extra_model_discovery_and_422_retry(self) -> None:
        import os
        from modules import config

        env_patch = {
            "GROQ_API_KEY": "gsk_primary_test",
            "GROQ_API_KEY_2": "gsk_secondary_test",
            "GROQ_API_KEYS": "gsk_secondary_test, gsk_third_test",
            "GROQ_MODEL_3": "llama-3.3-70b-versatile",
            "OPENROUTER_MODEL_EXTRA": "qwen/qwen3-235b-a22b:free",
            "NVIDIA_MODEL_4": "nvapi-should-ignore-secret",
            "NVIDIA_MODEL_5": "nvidia/nemotron-3-nano-30b-a3b",
        }
        with patch.dict(os.environ, env_patch, clear=False):
            gkeys = config.get_provider_keys("groq")
            self.assertEqual(gkeys, ["gsk_primary_test", "gsk_secondary_test", "gsk_third_test"])
            secrets = config.all_configured_secrets()
            self.assertIn("gsk_third_test", secrets)

            extras = config.discover_extra_models_from_secrets()
            extra_pairs = {(e["provider"], e["model"]) for e in extras}
            self.assertIn(("groq", "llama-3.3-70b-versatile"), extra_pairs)
            self.assertIn(("openrouter", "qwen/qwen3-235b-a22b:free"), extra_pairs)
            self.assertNotIn(("nvidia", "nvapi-should-ignore-secret"), extra_pairs)
            self.assertNotIn(("nvidia", "nvidia/nemotron-3-nano-30b-a3b"), extra_pairs)

            specs = model_router._default_model_specs()
            ids = {s.id for s in specs}
            self.assertIn("groq:openai/gpt-oss-120b", ids)
            self.assertIn("gemini:gemini-2.5-flash", ids)
            self.assertIn("groq:llama-3.3-70b-versatile", ids)
            self.assertIn("openrouter:qwen/qwen3-235b-a22b:free", ids)

        # Kiểm tra HTTP 422 tự retry bỏ stream_options
        seen_payloads: list[dict] = []

        class FakeResp:
            def __init__(self, status_code: int, lines: list[str]) -> None:
                self.status_code = status_code
                self._lines = lines

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b""

            def iter_lines(self):
                return iter(self._lines)

        def fake_post(url, headers=None, payload=None, stream=True):
            seen_payloads.append(dict(payload or {}))
            if payload and "stream_options" in payload:
                return FakeResp(422, [])
            return FakeResp(200, ['data: {"choices":[{"delta":{"content":"OK"}}]}', "data: [DONE]"])

        cli = brain.NvidiaClient(model="nvidia/nemotron-3.5-bolt-e4b", api_key="nvapi-test")
        with patch.object(brain, "_post_json", side_effect=fake_post):
            events = list(cli.stream_events([{"role": "user", "content": "hi"}]))
        self.assertEqual(len(seen_payloads), 2)
        self.assertIn("stream_options", seen_payloads[0])
        self.assertNotIn("stream_options", seen_payloads[1])
        self.assertIn(("text", "OK"), events)


if __name__ == "__main__":
    unittest.main()
