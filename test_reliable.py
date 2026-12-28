import hashlib
import hmac
import json
import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pymongo.errors import DuplicateKeyError

import reliable
import migrate_bot_indexes


class ReliableTests(unittest.TestCase):
    def test_signature_uses_raw_body_and_rejects_bad_headers(self):
        body = b'{"hello": "world"}'
        signature = "sha256=" + hmac.new(b"secret", body, hashlib.sha256).hexdigest()
        self.assertTrue(reliable.signature_valid(body, signature, "secret"))
        for invalid in (None, "", "sha256=wrong", "sha256=" + "é" * 64, signature.upper()):
            self.assertFalse(reliable.signature_valid(body, invalid, "secret"))
        self.assertFalse(reliable.signature_valid(body + b" ", signature, "secret"))

    def test_webhook_authenticates_before_processing(self):
        app = FastAPI()
        app.post("/webhook")(lambda: None)
        async def endpoint(request: reliable.Request):
            return await reliable.receive_reliable_webhook(request, None, None)
        app = FastAPI()
        app.post("/webhook")(endpoint)
        cfg = {"META_APP_SECRET": "secret"}
        body = b'{"entry": []}'
        signature = "sha256=" + hmac.new(b"secret", body, hashlib.sha256).hexdigest()
        with patch.object(reliable, "configuration", return_value=cfg), patch.object(reliable, "handle_payload") as handle:
            client = TestClient(app)
            self.assertEqual(client.post("/webhook", content=body).status_code, 403)
            handle.assert_not_called()
            self.assertEqual(client.post("/webhook", content=body, headers={"X-Hub-Signature-256": signature}).status_code, 200)
            handle.assert_called_once()

    def test_search_omits_category_and_distinguishes_provider_failure(self):
        cfg = {"PARTFINDR_API_URL": "https://example.test/api", "PARTFINDR_BOT_SECRET": "secret"}
        response = MagicMock()
        response.json.return_value = {"data": []}
        with patch.object(reliable.requests, "post", return_value=response) as post:
            self.assertEqual(reliable.search(cfg, "filter"), [])
            self.assertEqual(post.call_args.kwargs["json"], {"partName": "filter"})
        with patch.object(reliable.requests, "post", side_effect=reliable.requests.Timeout):
            with self.assertRaises(reliable.requests.Timeout):
                reliable.search(cfg, "filter")

    def test_duplicate_is_not_replied_to(self):
        db = MagicMock()
        db.bot_messages.insert_one.side_effect = DuplicateKeyError("duplicate")
        with patch.object(reliable, "send_message") as send:
            reliable.process_message({"BOT_STATE_HMAC_KEY": "secret"}, db, {"id": "id", "from": "sender"}, None, None)
            send.assert_not_called()

    def test_batch_processes_all_messages_and_ignores_status(self):
        client = MagicMock()
        db = client.__getitem__.return_value
        db.bot_messages.list_indexes.return_value = [{"key": {"expiresAt": 1}, "expireAfterSeconds": 0}]
        db.bot_conversations.list_indexes.return_value = [{"key": {"expiresAt": 1}, "expireAfterSeconds": 0}]
        payload = {"entry": [{"changes": [{"value": {"statuses": [{}], "messages": [{"id": "1"}, {"id": "2"}]}}]}]}
        with patch.object(reliable, "MongoClient", return_value=client), patch.object(reliable, "process_message") as process:
            reliable.handle_payload({"BOT_MONGODB_URI": "x", "BOT_MONGODB_DATABASE": "test"}, payload, None, None)
            self.assertEqual(process.call_count, 2)

    def test_missing_retention_index_prevents_processing(self):
        client = MagicMock()
        db = client.__getitem__.return_value
        db.bot_messages.list_indexes.return_value = [{"key": {"_id": 1}}]
        with patch.object(reliable, "MongoClient", return_value=client), patch.object(reliable, "process_message") as process:
            with self.assertRaises(RuntimeError):
                reliable.handle_payload({"BOT_MONGODB_URI": "x", "BOT_MONGODB_DATABASE": "test"}, {"entry": []}, None, None)
            process.assert_not_called()

    def test_successful_message_uses_hashed_keys_and_expiring_state(self):
        db = MagicMock()
        db.bot_conversations.find_one.return_value = None
        message = {"id": "message-id", "from": "sender", "type": "text", "text": {"body": "hello"}}
        cfg = {"BOT_STATE_HMAC_KEY": "secret"}
        with patch.object(reliable, "reply_for", return_value=("Hello", [])), patch.object(reliable, "send_message") as send:
            reliable.process_message(cfg, db, message, None, None)
        message_record = db.bot_messages.insert_one.call_args.args[0]
        self.assertNotEqual(message_record["_id"], "message-id")
        self.assertIn("expiresAt", message_record)
        session_key = db.bot_conversations.update_one.call_args.args[0]["_id"]
        self.assertNotEqual(session_key, "sender")
        send.assert_called_once_with(cfg, "sender", "Hello")

    def test_unavailable_search_never_uses_inventory(self):
        groq = MagicMock()
        groq.with_options.return_value.chat.completions.create.return_value.choices[0].message.content = json.dumps({"intent": "SEARCH", "search_part": "filter"})
        with patch.object(reliable, "search", side_effect=reliable.requests.Timeout):
            reply, _ = reliable.reply_for({}, {"type": "text", "text": {"body": "filter"}}, [], groq, None)
        self.assertIn("temporarily unavailable", reply)

    def test_image_failure_and_unsupported_message_are_explained(self):
        with patch.object(reliable, "image_description", side_effect=ValueError):
            reply, _ = reliable.reply_for({}, {"type": "image"}, [], None, None)
        self.assertIn("photo", reply)
        reply, _ = reliable.reply_for({}, {"type": "audio"}, [], None, None)
        self.assertIn("text", reply)

    def test_results_warn_about_fitment_and_price(self):
        result = reliable.format_results([{"partName": "Filter", "price": 100}])
        self.assertIn("confirm fitment", result)
        self.assertIn("price", result)

    def test_index_migration_defaults_to_dry_run(self):
        client = MagicMock()
        with patch("sys.argv", ["migrate_bot_indexes.py", "--database", "test"]), \
                patch.dict("os.environ", {"BOT_MONGODB_URI": "mongodb://example.test"}), \
                patch.object(migrate_bot_indexes, "MongoClient", return_value=client):
            migrate_bot_indexes.main()
        client.__getitem__.return_value.__getitem__.return_value.create_index.assert_not_called()

    def test_index_migration_apply_requires_backup_confirmation(self):
        with patch("sys.argv", ["migrate_bot_indexes.py", "--database", "test", "--apply"]), \
                patch.object(migrate_bot_indexes, "MongoClient") as client:
            with self.assertRaises(SystemExit):
                migrate_bot_indexes.main()
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
