import unittest
from unittest.mock import MagicMock, patch

from FYP2.services.chatbot.chat_service import process_text_chat
from FYP2.services.chatbot.llm_service import stream_llm_reply


class TextChatTests(unittest.TestCase):
    @patch("FYP2.services.chatbot.llm_service.ollama.post")
    def test_chat_uses_ollama_generation_limits(self, post):
        response = post.return_value.__enter__.return_value
        response.iter_lines.return_value = [
            b'{"thinking":"internal"}', b'{"response":"Hello","done":true}'
        ]
        self.assertEqual(list(stream_llm_reply("Hi", "qwen3:4b")), ["Hello"])
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("num_predict", payload["options"])
        self.assertNotIn("num_ctx", payload["options"])
        self.assertNotIn("think", payload)

    def test_empty_message_raises_error(self):
        mock_db = MagicMock()
        with self.assertRaises(ValueError):
            process_text_chat(session_id=1, message="   ", db_conn=mock_db)

    @patch("FYP2.services.chatbot.chat_service.save_exchange")
    @patch("FYP2.services.chatbot.chat_service.get_latest_emotion", return_value="CALM")
    def test_greeting_text_processing(self, mock_emotion, mock_save):
        mock_db = MagicMock()
        result = process_text_chat(
            session_id=99,
            message="Hello Advisor",
            db_conn=mock_db,
            student_id="2023-ARID-0274",
            emotion="CALM",
            generate_audio=False,
        )
        self.assertEqual(result["user_text"], "Hello Advisor")
        self.assertIn("academic advisor", result["bot_text"].lower())
        self.assertIsNone(result["user_audio_url"])
        self.assertIsNone(result["bot_audio_url"])
        self.assertEqual(result["user_emotion"], "CALM")
        self.assertEqual(result["response_language"], "english")
        mock_save.assert_called_once()


if __name__ == "__main__":
    unittest.main()

