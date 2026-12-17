from __future__ import annotations

import unittest

from modules import brain, config, web_search
from modules.security import redact_secrets, validate_outbound_url


class TestSecurityAndConfig(unittest.TestCase):
    def test_redact_secrets_masks_known_patterns_and_explicit_values(self) -> None:
        raw = (
            "Error calling https://api.example.com?api_key=AIzaSyDummySecretValue1234567890 "
            "with Authorization: Bearer gsk_supersecretkey12345678901234 and custom=my_secret_token_99"
        )
        redacted = redact_secrets(raw, extra_secrets=["my_secret_token_99"])
        self.assertNotIn("AIzaSyDummySecretValue1234567890", redacted)
        self.assertNotIn("gsk_supersecretkey12345678901234", redacted)
        self.assertNotIn("my_secret_token_99", redacted)
        self.assertIn("REDACTED", redacted)

    def test_validate_outbound_url_blocks_ssrf_targets(self) -> None:
        blocked = [
            "http://127.0.0.1:8501/admin",
            "http://localhost:8000/",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.5/internal",
            "http://192.168.1.1/",
            "http://[::1]:8080/",
            "file:///etc/passwd",
            "ftp://example.com/file",
        ]
        for url in blocked:
            ok, reason = validate_outbound_url(url, resolve_dns=False)
            self.assertFalse(ok, f"Expected blocked URL: {url}")
            self.assertTrue(reason)

    def test_fetch_url_content_rejects_local_ip_without_network(self) -> None:
        res = web_search.fetch_url_content("http://127.0.0.1:8501/")
        self.assertEqual(res["content"], "")

    def test_config_and_brain_constants_are_synced(self) -> None:
        self.assertEqual(brain.AUTO_MODEL_ID, config.AUTO_MODEL_ID)
        self.assertEqual(brain.MAX_OUTPUT_TOKENS, config.MAX_OUTPUT_TOKENS)
        self.assertEqual(brain.MAX_DOC_CHARS, config.MAX_DOC_CHARS)
        self.assertIn("pptx", config.ALLOWED_UPLOAD_TYPES)


if __name__ == "__main__":
    unittest.main()
