import json
import unittest
from unittest.mock import MagicMock, patch

import assistance


class AssistanceTests(unittest.TestCase):
    def test_hazard_offers_referral_without_requesting_location(self):
        reply, _, state = assistance.respond({}, {"type": "text", "text": {"body": "My brakes failed"}}, {}, None, None)
        self.assertIn("Stop driving", reply)
        self.assertEqual(state, "consent")
        self.assertNotIn("city", reply.lower())

    def test_declined_referral_does_not_request_location(self):
        with patch.object(assistance, "mechanic_results") as search:
            reply, _, state = assistance.respond({}, {"type": "text", "text": {"body": "no"}}, {"referralState": "consent"}, None, None)
        self.assertIsNone(state)
        self.assertIn("No problem", reply)
        search.assert_not_called()

    def test_consent_precedes_typed_location_search(self):
        _, _, state = assistance.respond({}, {"type": "text", "text": {"body": "yes"}}, {"referralState": "consent"}, None, None)
        self.assertEqual(state, "location")
        with patch.object(assistance, "mechanic_results", return_value=[] ) as search:
            reply, _, state = assistance.respond({}, {"type": "text", "text": {"body": "Abuja, Wuse"}}, {"referralState": state}, None, None)
        search.assert_called_once_with({}, city="Abuja", area="Wuse")
        self.assertIn("couldn't find", reply)
        self.assertIsNone(state)

    def test_shared_location_is_not_saved_in_history(self):
        message = {"type": "location", "location": {"latitude": 9.1, "longitude": 7.2}}
        history = [{"role": "user", "content": "help"}]
        with patch.object(assistance, "mechanic_results", return_value=[]) as search:
            _, returned, state = assistance.respond({}, message, {"referralState": "location", "history": history}, None, None)
        self.assertEqual(returned, history)
        self.assertEqual(state, "wider_location")
        search.assert_called_once_with({}, latitude=9.1, longitude=7.2)

    def test_unrequested_location_does_not_trigger_search(self):
        with patch.object(assistance, "mechanic_results") as search:
            _, _, state = assistance.respond({}, {"type": "location", "location": {"latitude": 9, "longitude": 7}}, {}, None, None)
        self.assertEqual(state, "consent")
        search.assert_not_called()

    def test_wider_search_requires_location_to_be_shared_again(self):
        message = {"type": "location", "location": {"latitude": 9.1, "longitude": 7.2}}
        with patch.object(assistance, "mechanic_results", return_value=[]) as search:
            _, history, state = assistance.respond({}, message, {"referralState": "wider_location"}, None, None)
        search.assert_called_once_with({}, latitude=9.1, longitude=7.2, radius_metres=25000)
        self.assertEqual(history, [])
        self.assertIsNone(state)

    def test_language_model_cannot_ask_for_city_without_consent(self):
        groq = MagicMock()
        groq.with_options.return_value.chat.completions.create.return_value.choices[0].message.content = json.dumps({"intent": "CHAT", "reply": "What city are you in?"})
        reply, _, state = assistance.respond({}, {"type": "text", "text": {"body": "I need help"}}, {}, groq, None)
        self.assertEqual(state, "consent")
        self.assertNotIn("city", reply.lower())

    def test_hazard_during_location_request_takes_priority(self):
        reply, _, state = assistance.respond({}, {"type": "text", "text": {"body": "My car is on fire"}}, {"referralState": "location"}, None, None)
        self.assertIn("Stop driving", reply)
        self.assertEqual(state, "consent")

    def test_safety_critical_repair_is_referred_without_steps(self):
        reply, _, state = assistance.respond({}, {"type": "text", "text": {"body": "How do I replace the brake pads?"}}, {}, None, None)
        self.assertIn("qualified mechanic", reply)
        self.assertNotIn("step 1", reply.lower())
        self.assertEqual(state, "consent")

    def test_misfire_is_not_mistaken_for_fire(self):
        groq = MagicMock()
        groq.with_options.return_value.chat.completions.create.return_value.choices[0].message.content = json.dumps({"intent": "CHAT", "reply": "When does the misfire happen?"})
        reply, _, state = assistance.respond({}, {"type": "text", "text": {"body": "My car has a misfire"}}, {}, groq, None)
        self.assertIn("misfire", reply)
        self.assertIsNone(state)

    def test_chat_maintains_context(self):
        groq = MagicMock()
        groq.with_options.return_value.chat.completions.create.return_value.choices[0].message.content = json.dumps({"intent": "CHAT", "reply": "What model is your car?"})
        reply, history, _ = assistance.respond({}, {"type": "text", "text": {"body": "It makes a noise"}}, {}, groq, None)
        self.assertIn("model", reply)
        self.assertEqual(len(history), 2)


if __name__ == "__main__":
    unittest.main()
