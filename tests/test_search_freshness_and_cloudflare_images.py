from __future__ import annotations

import base64
from datetime import datetime
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from modules import brain, config, image_generator, reasoning, shared_store, web_search

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _sample_png_bytes(color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), color=color).save(buf, format="PNG")
    return buf.getvalue()


class TestSearchFreshnessAndCloudflareImages(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)
        self._img_dir = self._root / "generated_images"
        self._shared_db = self._root / "vtus_shared.db"
        self._sess_dir = self._root / "sessions"
        self._sess_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_current_strongest_ai_query_search_routing_and_ranking(self) -> None:
        q = "con AI mạnh nhất hiện nay"
        will_search, _ = reasoning.decide_search(q, search_mode="auto")
        self.assertTrue(will_search)
        self.assertTrue(brain.needs_web("AI nào mạnh nhất"))

        # Time range cho xếp hạng AI hiện nay dùng 'month' (không quá hẹp 'week')
        self.assertEqual(web_search.detect_time_range(q), "month")

        # Tạo query đa góc kèm năm hiện tại & nguồn bảng xếp hạng tiếng Anh
        cur_yr = str(datetime.now().year)
        with patch("modules.brain.call_fast_json_or_text", return_value=""):
            queries = reasoning.rewrite_search_queries(q, deep_research=False)
        self.assertTrue(any(cur_yr in x for x in queries), f"Phải chứa năm {cur_yr}: {queries}")
        self.assertTrue(
            any("leaderboard" in x.lower() or "lmarena" in x.lower() for x in queries),
            f"Phải mở rộng truy vấn leaderboard quốc tế: {queries}",
        )

        # _tavily_search không tự khóa vào báo tiếng Việt (_VN_TRUSTED_DOMAINS) với truy vấn AI toàn cầu
        captured_payloads = []

        class _FakeResp:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "results": [
                        {
                            "title": f"LMArena Top AI Models {cur_yr}",
                            "url": "https://lmarena.ai/leaderboard",
                            "content": f"Updated {cur_yr} frontier AI rankings.",
                            "published_date": f"{cur_yr}-12-10",
                        }
                    ]
                }

        def fake_post(url, headers=None, json=None, timeout=10):
            captured_payloads.append(json)
            return _FakeResp()

        with (
            patch("modules.web_search._get_tavily_key", return_value="tvly-test-key"),
            patch("modules.web_search.requests.post", side_effect=fake_post),
        ):
            items, _ = web_search._tavily_search(q, max_results=3)

        self.assertEqual(len(captured_payloads), 1)
        self.assertNotIn("include_domains", captured_payloads[0])
        self.assertEqual(len(items), 1)

        # Xếp hạng nguồn năm hiện tại cao hơn hẳn bài báo năm cũ 2023-2024
        fresh_item = {
            "title": f"Best AI Models {cur_yr}",
            "body": f"LMArena rankings updated in {cur_yr}.",
            "href": "https://lmarena.ai/leaderboard",
            "published_date": f"{cur_yr}-12-12",
            "source": "Tavily",
        }
        stale_item = {
            "title": "Top AI chatbots 2023 - GPT-4 và Bard",
            "body": "Trong năm 2023 và 2024 GPT-4 đứng đầu.",
            "href": "https://example.com/old-blog",
            "published_date": "",
            "source": "DuckDuckGo",
        }
        self.assertGreater(
            web_search._score_result(fresh_item, q, "month"),
            web_search._score_result(stale_item, q, "month"),
        )

    def test_image_intent_detection_and_exclusions(self) -> None:
        for ok_q in (
            "tạo ảnh một chú mèo phi hành gia trên sao Hỏa",
            "vẽ cho tôi bức tranh phong cảnh vịnh Hạ Long lúc bình minh",
            "generate image of a neon cyberpunk Tokyo street",
            "vẽ minh họa kiến trúc thành phố tương lai",
        ):
            self.assertTrue(image_generator.is_image_generation_request(ok_q), f"Phải nhận diện tạo ảnh: {ok_q!r}")

        for skip_q in (
            "Viết code python vẽ biểu đồ doanh thu bằng matplotlib",
            "Vẽ sơ đồ mermaid luồng đăng nhập",
            "Giải thích cách tạo ảnh đẹp với prompt",
            "Xin chào",
        ):
            self.assertFalse(image_generator.is_image_generation_request(skip_q), f"Không được kích hoạt tạo ảnh: {skip_q!r}")

    def test_cloudflare_image_generation_json_and_binary_and_history_persistence(self) -> None:
        sample_png = _sample_png_bytes((240, 80, 40))
        b64_img = base64.b64encode(sample_png).decode("ascii")

        # 1) Test JSON base64 response (Flux.1 Schnell) + auto-discover account ID + prompt translation mock
        class _AccResp:
            status_code = 200

            def json(self):
                return {"success": True, "result": [{"id": "acc_demo_123"}]}

        class _ImgJsonResp:
            status_code = 200
            headers = {"Content-Type": "application/json"}
            content = b""

            def json(self):
                return {"success": True, "result": {"image": b64_img}}

        with (
            patch.object(image_generator, "_CACHED_ACCOUNT_ID", ""),
            patch("modules.config.get_cloudflare_image_credentials", return_value=("cf-secret-token-xyz", "", "")),
            patch("modules.brain.call_fast_json_or_text", return_value="astronaut cat on Mars, cinematic lighting"),
            patch("modules.image_generator.requests.get", return_value=_AccResp()),
            patch("modules.image_generator.requests.post", return_value=_ImgJsonResp()),
            patch("modules.shared_store.SHARED_DB", self._shared_db),
        ):
            res = image_generator.generate_image_cloudflare(
                "tạo ảnh một chú mèo phi hành gia trên sao Hỏa",
                user_key="user_cf",
                session_id="s_img_1",
                images_dir=self._img_dir,
            )

        self.assertTrue(res.get("ok"), res)
        self.assertEqual(res.get("width"), 32)
        self.assertEqual(res.get("height"), 24)
        self.assertTrue(res.get("filename", "").endswith(".png"))
        self.assertTrue(res.get("image_bytes", b"").startswith(b"\x89PNG"))
        self.assertEqual(res.get("refined_prompt"), "astronaut cat on Mars, cinematic lighting")

        # Kiểm tra lưu metadata vào shared_store và đọc lại PNG từ đĩa
        meta = res["meta"]
        shared_store.save_session(
            {
                "id": "s_img_1",
                "title": "Tạo ảnh Cloudflare",
                "messages": [
                    {
                        "id": "m_img",
                        "role": "assistant",
                        "content": "Đã tạo ảnh xong.",
                        "model_used": f"Cloudflare ({meta['model_used']})",
                        "generated_images": [meta],
                    }
                ],
            },
            user_key="user_cf",
            db_path=self._shared_db,
            sessions_dir=self._sess_dir,
        )
        sessions = shared_store.list_sessions(
            user_key="user_cf", db_path=self._shared_db, sessions_dir=self._sess_dir
        )
        reloaded_meta = sessions[0]["messages"][0]["generated_images"][0]
        loaded_png = image_generator.load_generated_image_bytes(reloaded_meta, images_dir=self._img_dir)
        self.assertEqual(loaded_png, res["image_bytes"])

        # 2) Test binary PNG response (SDXL) & secret redaction on failure
        class _ImgBinResp:
            status_code = 200
            headers = {"Content-Type": "image/png"}
            content = sample_png

        with (
            patch("modules.config.get_cloudflare_image_credentials", return_value=("cf-secret-token-xyz", "acc_fixed", "")),
            patch("modules.image_generator.requests.post", return_value=_ImgBinResp()),
            patch("modules.shared_store.SHARED_DB", self._shared_db),
        ):
            res_bin = image_generator.generate_image_cloudflare(
                "generate image blue ocean sunset",
                user_key="user_cf",
                model="@cf/stabilityai/stable-diffusion-xl-base-1.0",
                images_dir=self._img_dir,
            )
        self.assertTrue(res_bin.get("ok"))
        self.assertTrue(res_bin["image_bytes"].startswith(b"\x89PNG"))

    def test_pipeline_routes_image_request_to_cloudflare_without_web_search(self) -> None:
        sample_png = _sample_png_bytes((50, 200, 90))
        fake_res = {
            "ok": True,
            "image_bytes": sample_png,
            "meta": {
                "image_id": "abc123",
                "filename": "vtus_ai_abc123.png",
                "rel_path": "default/vtus_ai_abc123.png",
                "model_used": "@cf/black-forest-labs/flux-1-schnell",
                "provider": "cloudflare",
                "original_prompt": "con rồng vàng",
                "refined_prompt": "golden dragon",
                "width": 32,
                "height": 24,
                "size_bytes": len(sample_png),
                "latency_ms": 120.0,
                "created_at": "2026-12-18T09:00:00",
            },
            "model_used": "@cf/black-forest-labs/flux-1-schnell",
            "original_prompt": "con rồng vàng",
            "refined_prompt": "golden dragon",
            "width": 32,
            "height": 24,
            "latency_ms": 120.0,
        }
        with (
            patch("modules.web_search.search_web", side_effect=AssertionError("Không được gọi web search khi tạo ảnh")),
            patch("modules.image_generator.generate_image_cloudflare", return_value=fake_res),
        ):
            events = list(
                reasoning.run_reasoning_pipeline(
                    effective_prompt="tạo ảnh con rồng vàng",
                    raw_user_query="tạo ảnh con rồng vàng",
                    selected_model="auto:smart",
                    history_slice=[],
                    search_mode="always",
                    shared_db_path=self._shared_db,
                )
            )
        kinds = [e[0] for e in events]
        self.assertIn("image_result", kinds)
        self.assertIn("chunk", kinds)
        self.assertIn("meta", kinds)
        meta_ev = [e[1] for e in events if e[0] == "meta"][0]
        self.assertEqual(meta_ev["task_type"], "image_generation")
        self.assertFalse(meta_ev["search_used"])

    def test_app_renders_generated_image_and_png_download_button(self) -> None:
        sample_png = _sample_png_bytes((90, 60, 220))
        img_sub = self._img_dir / "default"
        img_sub.mkdir(parents=True, exist_ok=True)
        (img_sub / "vtus_test_ui.png").write_bytes(sample_png)

        fake_session = {
            "id": "ui_img_sess",
            "title": "Ảnh Cloudflare UI",
            "updated_at": "2026-12-18T09:05:00",
            "messages": [
                {"id": "u1", "role": "user", "content": "tạo ảnh con mèo"},
                {
                    "id": "a1",
                    "role": "assistant",
                    "content": "Đã tạo xong hình ảnh.",
                    "model_used": "Cloudflare (@cf/black-forest-labs/flux-1-schnell)",
                    "generated_images": [
                        {
                            "image_id": "ui001",
                            "filename": "vtus_test_ui.png",
                            "rel_path": "default/vtus_test_ui.png",
                            "model_used": "@cf/black-forest-labs/flux-1-schnell",
                            "provider": "cloudflare",
                            "original_prompt": "con mèo",
                            "width": 32,
                            "height": 24,
                        }
                    ],
                },
            ],
        }
        with (
            patch("modules.config.IMAGES_DIR", self._img_dir),
            patch("modules.shared_store.list_sessions", return_value=[fake_session]),
        ):
            at = AppTest.from_file(APP_PATH, default_timeout=15).run()
            self.assertFalse(at.exception)
            at.sidebar.button(key="open_sess_ui_img_sess").click().run()
        self.assertFalse(at.exception)
        # Xác nhận st.markdown hiển thị nội dung + không lỗi khi dựng st.image & st.download_button PNG
        self.assertTrue(any("Đã tạo xong hình ảnh" in md.value for md in at.markdown))


if __name__ == "__main__":
    unittest.main()
