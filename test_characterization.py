"""Characterize the original behavior while W14 is disabled."""
import importlib
import asyncio
import json
import os
import sys
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("GROQ_API_KEY", "test-key")
os.environ.setdefault("GEMINI_API_KEY", "test-key")

with patch("requests.get", side_effect=RuntimeError("offline")):
    sys.modules.pop("main", None)
    bot = importlib.import_module("main")


class ExistingBehavior(unittest.TestCase):
    def setUp(self):
        bot.USER_SESSIONS.clear()

    def test_session_history_expires_after_24_hours(self):
        history, reset = bot.get_session("sender")
        self.assertFalse(reset)
        history.append({"role": "user", "content": "hello"})
        bot.USER_SESSIONS["sender"]["last_updated"] = time.time() - 86401
        history, reset = bot.get_session("sender")
        self.assertTrue(reset)
        self.assertEqual(history, [])

    def test_legacy_search_sends_null_category_and_masks_errors(self):
        response = MagicMock()
        response.json.return_value = {"data": []}
        with patch.object(bot.requests, "post", return_value=response) as post:
            self.assertEqual(bot.search_partfindr_backend("filter"), [])
            self.assertIsNone(post.call_args.kwargs["json"]["category"])
        with patch.object(bot.requests, "post", side_effect=RuntimeError("offline")):
            self.assertEqual(bot.search_partfindr_backend("filter"), [])

    def test_legacy_fallback_matches_separate_inventory(self):
        with patch.object(bot, "INVENTORY", [{"part_name": "filter", "vehicle": "camry"}]):
            result, score = bot.local_best_match("filter", "camry")
        self.assertEqual(result["part_name"], "filter")
        self.assertGreater(score, 60)

    def test_legacy_text_and_image_go_through_conversation_router(self):
        for message in (
            {"type": "text", "from": "sender", "text": {"body": "hello"}},
            {"type": "image", "from": "sender", "image": {"id": "123"}},
        ):
            request = MagicMock()
            async def body():
                return {"entry": [{"changes": [{"value": {"messages": [message]}}]}]}
            request.json = body
            groq = MagicMock()
            groq.chat.completions.create.return_value.choices[0].message.content = json.dumps({"intent": "CHAT", "reply": "hello"})
            gemini = MagicMock()
            gemini.models.generate_content.return_value.text = "PART: filter | MODEL: unknown"
            media = MagicMock()
            media.json.return_value = {"url": "https://example.test/image"}
            media.content = b"image"
            with patch.dict(os.environ, {"BOT_RELIABILITY_ENABLED": "false"}), \
                    patch.object(bot, "groq_client", groq), patch.object(bot, "gemini_client", gemini), \
                    patch.object(bot.requests, "get", return_value=media), patch.object(bot, "send_whatsapp_message") as send:
                self.assertEqual(asyncio.run(bot.receive_message(request)), {"status": "ok"})
                send.assert_called_with("sender", "hello")


if __name__ == "__main__":
    unittest.main()
