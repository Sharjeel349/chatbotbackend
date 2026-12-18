import unittest
from unittest.mock import MagicMock, patch

import requests

from FYP2.services.analytics import advice_service


class AdviceTests(unittest.TestCase):
    @patch.object(advice_service.ollama, "post")
    def test_boolean_outputs_only(self, post):
        question = "Mujhe semester freeze karna chahiye ya nahi?"
        for output, expected in [("true", True), (" FALSE\n", False), ("maybe", None),
                                 ("not true", None), ("", None), (None, None)]:
            with self.subTest(output=output):
                post.return_value.json.return_value = {"response": output}
                self.assertIs(advice_service.classify_advice(question), expected)
        request = post.call_args.kwargs["json"]
        self.assertEqual(request["prompt"], question)
        self.assertEqual(request["format"], {"type": "boolean"})
        self.assertFalse(request["stream"])

    @patch.object(advice_service, "get_connection")
    @patch.object(advice_service, "classify_advice", side_effect=[True, False, None])
    def test_updates_only_pending_student_messages(self, classify, connect):
        db = connect.return_value
        cur = db.cursor.return_value.__enter__.return_value
        cur.fetchall.return_value = [
            {"message_text": "Should I drop OOP?", "ids": [1, 4]},
            {"message_text": "What is my GPA?", "ids": [2]},
            {"message_text": "Unclear message", "ids": [3]},
        ]
        cur.rowcount = 1
        advice_service.classify_pending()
        select, first, second = cur.execute.call_args_list
        self.assertIn("sender = 'User'", select.args[0])
        self.assertIn("topic <> 'excluded'", select.args[0])
        self.assertIn("is_suggestive IS NULL", select.args[0])
        self.assertIn("is_suggestive IS NULL", first.args[0])
        self.assertEqual(first.args[1], (True, [1, 4], "Should I drop OOP?"))
        self.assertEqual(second.args[1], (False, [2], "What is my GPA?"))
        self.assertEqual(classify.call_count, 3)
        db.close.assert_called_once()

    @patch.object(advice_service, "get_connection")
    @patch.object(advice_service.ollama, "post", side_effect=requests.Timeout)
    def test_timeout_leaves_label_pending(self, post, connect):
        cur = connect.return_value.cursor.return_value.__enter__.return_value
        cur.fetchall.return_value = [{"message_text": "What should I do?", "ids": [1]}]
        with self.assertRaises(requests.Timeout):
            advice_service.classify_pending()
        self.assertEqual(cur.execute.call_count, 1)
        connect.return_value.close.assert_called_once()

    @patch.object(advice_service, "get_connection")
    @patch.object(advice_service.ollama, "post")
    def test_no_model_request_when_queue_is_empty(self, post, connect):
        cur = connect.return_value.cursor.return_value.__enter__.return_value
        cur.fetchall.return_value = []
        self.assertEqual(advice_service.classify_pending(), 0)
        post.assert_not_called()
