"""Opt-in local webhook test using the configured app secret and no provider calls."""
import hashlib
import hmac
import os
import unittest
from unittest.mock import patch

from dotenv import load_dotenv
from fastapi.testclient import TestClient


@unittest.skipUnless(os.getenv("BOT_CONFIGURED_SIGNATURE_TEST") == "true", "Configured signature test is opt-in")
class ConfiguredSignatureTest(unittest.TestCase):
    def test_configured_webhook_checks_signature(self):
        load_dotenv()
        with patch("requests.get", side_effect=RuntimeError("offline")):
            import main
        import reliable
        body = b'{"entry":[]}'
        signature = "sha256=" + hmac.new(os.environ["META_APP_SECRET"].encode(), body, hashlib.sha256).hexdigest()
        with patch.object(reliable, "handle_payload") as handle:
            client = TestClient(main.app)
            self.assertEqual(client.post("/webhook", content=body).status_code, 403)
            self.assertEqual(client.post("/webhook", content=body + b" ", headers={"X-Hub-Signature-256": signature}).status_code, 403)
            self.assertEqual(client.post("/webhook", content=body, headers={"X-Hub-Signature-256": signature}).status_code, 200)
            handle.assert_called_once()


if __name__ == "__main__":
    unittest.main()
