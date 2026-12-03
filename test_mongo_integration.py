"""Opt-in MongoDB integration test; writes only short-lived bot test records."""
import os
import unittest
import uuid
from unittest.mock import patch

from dotenv import load_dotenv
from pymongo import MongoClient

import reliable


@unittest.skipUnless(os.getenv("BOT_MONGO_INTEGRATION") == "true", "MongoDB integration is opt-in")
class MongoIntegration(unittest.TestCase):
    def test_storage_retention_and_duplicate_delivery(self):
        load_dotenv()
        database = os.environ["BOT_MONGODB_DATABASE"]
        if database != "mechanic_bot_db":
            self.fail("Unexpected test database; refusing to write")
        cfg = {"BOT_MONGODB_URI": os.environ["BOT_MONGODB_URI"],
               "BOT_MONGODB_DATABASE": database, "BOT_STATE_HMAC_KEY": os.environ["BOT_STATE_HMAC_KEY"]}
        marker = "integration-" + uuid.uuid4().hex
        sender = "integration-sender-" + uuid.uuid4().hex
        message = {"id": marker, "from": sender, "type": "text", "text": {"body": "test"}}
        payload = {"entry": [{"changes": [{"value": {"messages": [message]}}]}]}
        with patch.object(reliable, "reply_for", return_value=("test reply", [])), \
                patch.object(reliable, "send_message") as send:
            reliable.handle_payload(cfg, payload, None, None)
            reliable.handle_payload(cfg, payload, None, None)
            self.assertEqual(send.call_count, 1)
        with MongoClient(cfg["BOT_MONGODB_URI"], serverSelectionTimeoutMS=10000) as client:
            db = client[database]
            message_record = db.bot_messages.find_one({"_id": reliable.identity(marker, cfg["BOT_STATE_HMAC_KEY"])})
            session = db.bot_conversations.find_one({"_id": reliable.identity(sender, cfg["BOT_STATE_HMAC_KEY"])})
            self.assertIsNotNone(message_record)
            self.assertIsNotNone(session)
            self.assertIn("expiresAt", message_record)
            self.assertIn("expiresAt", session)
            for collection in (db.bot_messages, db.bot_conversations):
                self.assertTrue(any(dict(index["key"]) == {"expiresAt": 1} and index.get("expireAfterSeconds") == 0
                                    for index in collection.list_indexes()))


if __name__ == "__main__":
    unittest.main()
