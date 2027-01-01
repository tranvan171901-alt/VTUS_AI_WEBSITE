from __future__ import annotations

import base64
from datetime import datetime, timedelta
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from modules import (
    artifact_viewer,
    assistants,
    auth_gate,
    brain,
    cloud_sync,
    shared_store,
    voice_input,
)

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class TestPersonalChatbotUpgrades(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self._root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_auth_gate_password_and_sha256_hash(self) -> None:
        with patch.dict(os.environ, {"VTUS_ACCESS_PASSWORD": "", "VTUS_ACCESS_PIN": "", "VTUS_PASSWORD_HASH": ""}, clear=False):
            self.assertFalse(auth_gate.is_auth_enabled())
            self.assertTrue(auth_gate.verify_password("anything"))

        with patch.dict(os.environ, {"VTUS_ACCESS_PASSWORD": "my-secret-pass-123", "VTUS_PASSWORD_HASH": ""}, clear=False):
            self.assertTrue(auth_gate.is_auth_enabled())
            self.assertTrue(auth_gate.verify_password("my-secret-pass-123"))
            self.assertFalse(auth_gate.verify_password("wrong"))

        pw_hash = hashlib.sha256(b"pin-9876").hexdigest()
        with patch.dict(os.environ, {"VTUS_ACCESS_PASSWORD": "", "VTUS_PASSWORD_HASH": pw_hash}, clear=False):
            self.assertTrue(auth_gate.is_auth_enabled())
            self.assertTrue(auth_gate.verify_password("pin-9876"))
            self.assertFalse(auth_gate.verify_password("0000"))

    def test_cloud_sync_gist_push_and_pull(self) -> None:
        src_dir = self._root / "data_src"
        dst_dir = self._root / "data_dst"
        shared_store.save_session(
            {
                "id": "cloud_s1",
                "title": "Hội thoại cloud",
                "messages": [{"id": "m1", "role": "user", "content": "Kiểm tra sao lưu cloud"}],
            },
            user_key="default",
            db_path=src_dir / "vtus_shared.db",
            sessions_dir=src_dir / "sessions",
        )
        stored_b64: dict[str, str] = {}

        def fake_patch(url, headers=None, json=None, timeout=20):
            resp = MagicMock(status_code=200, text="ok")
            files = (json or {}).get("files") or {}
            stored_b64["content"] = files["vtus_backup.zip.b64"]["content"]
            return resp

        def fake_get(url, headers=None, timeout=20):
            resp = MagicMock(status_code=200)
            resp.json.return_value = {
                "files": {
                    "vtus_backup.zip.b64": {"content": stored_b64["content"], "truncated": False}
                }
            }
            return resp

        env = {"VTUS_BACKUP_GITHUB_TOKEN": "ghp_fake_token", "VTUS_BACKUP_GIST_ID": "abc123"}
        with (
            patch.dict(os.environ, env, clear=False),
            patch("modules.cloud_sync.requests.patch", side_effect=fake_patch),
            patch("modules.cloud_sync.requests.get", side_effect=fake_get),
        ):
            self.assertTrue(cloud_sync.is_cloud_sync_enabled())
            push_res = cloud_sync.push_backup_to_gist(src_dir)
            self.assertTrue(push_res["ok"])
            pull_res = cloud_sync.pull_backup_from_gist(dst_dir)
            self.assertTrue(pull_res["ok"])

        restored = shared_store.list_sessions(
            user_key="default",
            db_path=dst_dir / "vtus_shared.db",
            sessions_dir=dst_dir / "sessions",
        )
        self.assertTrue(any(s["id"] == "cloud_s1" for s in restored))

    def test_session_pin_rename_and_time_grouping(self) -> None:
        db = self._root / "shared.db"
        s_dir = self._root / "sessions"
        today_iso = datetime.now().isoformat(timespec="seconds")
        week_iso = (datetime.now() - timedelta(days=3)).isoformat(timespec="seconds")
        old_iso = (datetime.now() - timedelta(days=20)).isoformat(timespec="seconds")

        shared_store.save_session({"id": "s_old", "title": "Cũ", "updated_at": old_iso, "messages": []}, db_path=db, sessions_dir=s_dir)
        shared_store.save_session({"id": "s_week", "title": "Tuần này", "updated_at": week_iso, "messages": []}, db_path=db, sessions_dir=s_dir)
        shared_store.save_session({"id": "s_today", "title": "Hôm nay", "updated_at": today_iso, "messages": []}, db_path=db, sessions_dir=s_dir)

        shared_store.set_session_pinned("s_old", True, db_path=db)
        new_t = shared_store.rename_session("s_old", ".txt Đã đổi tên", db_path=db)
        self.assertEqual(new_t, "Đã đổi tên")

        items = shared_store.list_sessions(db_path=db, sessions_dir=s_dir)
        self.assertEqual(items[0]["id"], "s_old")
        self.assertTrue(items[0]["pinned"])
        groups = dict(shared_store.group_sessions_by_time(items))
        self.assertEqual([s["id"] for s in groups["Đã ghim"]], ["s_old"])
        self.assertEqual([s["id"] for s in groups["Hôm nay"]], ["s_today"])
        self.assertEqual([s["id"] for s in groups["7 ngày qua"]], ["s_week"])

    def test_personal_assistants_crud(self) -> None:
        ast_dir = self._root / "assistants"
        builtins = assistants.list_assistants(user_key="default", base_dir=ast_dir)
        self.assertGreaterEqual(len(builtins), 5)

        created = assistants.upsert_assistant(
            name="Ôn thi Vật lý",
            description="Giải thích cơ học",
            system_prompt="Luôn vẽ sơ đồ lực bằng lời trước khi giải.",
            reasoning_mode="balanced",
            search_mode="off",
            user_key="default",
            base_dir=ast_dir,
        )
        self.assertTrue(created["is_custom"])
        fetched = assistants.get_assistant(created["id"], user_key="default", base_dir=ast_dir)
        self.assertEqual(fetched["name"], "Ôn thi Vật lý")
        self.assertTrue(assistants.delete_assistant(created["id"], user_key="default", base_dir=ast_dir))
        self.assertFalse(assistants.delete_assistant("default", user_key="default", base_dir=ast_dir))

    def test_voice_input_groq_and_gemini_fallback(self) -> None:
        fake_groq_resp = MagicMock(status_code=200)
        fake_groq_resp.json.return_value = {"text": "Xin chào VTUS AI"}
        with (
            patch("modules.voice_input.config.get_provider_keys", side_effect=lambda p: ["gsk_test"] if p == "groq" else []),
            patch("modules.voice_input.requests.post", return_value=fake_groq_resp),
        ):
            r = voice_input.transcribe_audio_bytes(b"RIFF1234", filename="a.wav", mime_type="audio/wav")
            self.assertTrue(r["ok"])
            self.assertEqual(r["text"], "Xin chào VTUS AI")
            self.assertEqual(r["provider"], "Groq Whisper")

        fake_gem_resp = MagicMock(status_code=200)
        fake_gem_resp.json.return_value = {
            "candidates": [{"content": {"parts": [{"text": "Tạo báo cáo tuần"}]}}]
        }
        with (
            patch("modules.voice_input.config.get_provider_keys", side_effect=lambda p: ["AIza_test"] if p == "gemini" else []),
            patch("modules.voice_input.requests.post", return_value=fake_gem_resp),
        ):
            rg = voice_input.transcribe_audio_bytes(b"RIFF5678", mime_type="audio/wav")
            self.assertTrue(rg["ok"])
            self.assertEqual(rg["text"], "Tạo báo cáo tuần")

    def test_artifact_viewer_extraction_and_sandbox_uri(self) -> None:
        md = (
            "Đây là trang HTML mẫu:\n"
            "```html\n<div><h1>Xin chào</h1></div>\n```\n"
            "Và bảng CSV:\n"
            "```csv\nTên,Điểm\nAn,9\nBình,10\n```\n"
        )
        arts = artifact_viewer.extract_artifacts_from_markdown(md)
        self.assertEqual(len(arts), 2)
        self.assertEqual(arts[0]["lang"], "html")
        self.assertEqual(arts[1]["lang"], "csv")
        html_doc = artifact_viewer.build_sandboxed_html(arts[0])
        uri = artifact_viewer.html_to_data_uri(html_doc)
        self.assertTrue(uri.startswith("data:text/html;charset=utf-8;base64,"))
        decoded = base64.b64decode(uri.split(",", 1)[1]).decode("utf-8")
        self.assertIn("<h1>Xin chào</h1>", decoded)
        rows = artifact_viewer.parse_csv_rows(arts[1]["content"])
        self.assertEqual(rows, [["Tên", "Điểm"], ["An", "9"], ["Bình", "10"]])

    def test_fast_mode_uses_lean_prompt(self) -> None:
        fast_inst = brain.build_system_instruction(reasoning_mode="fast", search_mode="off")
        bal_inst = brain.build_system_instruction(reasoning_mode="balanced", search_mode="off")
        self.assertIn("Chế độ Nhanh", fast_inst)
        self.assertLess(len(fast_inst), len(bal_inst))

    def test_app_renders_personal_assistants_and_cloud_tab(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15).run()
        self.assertFalse(at.exception)
        self.assertTrue(any(sb.label == "Trợ lý cá nhân" for sb in at.sidebar.selectbox))
        at.sidebar.button(key="open_model_manager_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any(b.key == "learn_analyze_btn" for b in at.button))


if __name__ == "__main__":
    unittest.main()
