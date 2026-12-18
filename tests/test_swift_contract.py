"""Check the chat and audio fields consumed by the SwiftUI app."""

import io
import json
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from FYP2.core.database import get_db
from FYP2.main import app
from FYP2.services.chatbot import chat_service, message_service
from FYP2.services.voice import tts_service, voice_service


def wav_bytes():
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(bytes(3200))
    return audio.getvalue()


class SwiftChatTests(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        self.student = {"student_id": "S1", "name": "Test", "preferred_voice": "Daniel"}
        self.db.cursor.return_value.fetchone.return_value = self.student
        overrides = patch.dict(app.dependency_overrides, {get_db: lambda: self.db})
        overrides.start()
        self.addCleanup(overrides.stop)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_history_titles_keep_existing_swift_fields(self):
        self.db.cursor.return_value.fetchall.return_value = [
            {"session_id": 3, "title": "New Advisor Session", "start_time": None,
             "first_message": "  Mera  CGPA\nkitna hai?  "},
            {"session_id": 2, "title": "My study plan", "start_time": None,
             "first_message": "What should I take next?"},
            {"session_id": 1, "title": None, "start_time": None, "first_message": None},
        ]
        response = self.client.get("/api/student/S1/chat-sessions")
        self.assertEqual(response.status_code, 200)
        self.assertEqual([s["title"] for s in response.json()], [
            "Mera CGPA kitna hai?", "My study plan", "New Advisor Session",
        ])
        for row in response.json():
            self.assertEqual(set(row), {"session_id", "title", "start_time"})

    def test_long_titles_stop_at_a_word_boundary(self):
        question = "Which course should I take next semester if I have failed programming?"
        self.assertEqual(message_service.session_title("", question),
                         "Which course should I take next semester if I have failed…")
        self.assertEqual(message_service.session_title(None, "x" * 70), "x" * 59 + "…")

    def test_text_fields_and_optional_audio(self):
        for key in ("message", "text", "message_text"):
            with self.subTest(key=key):
                response = self.client.post("/api/14/text", json={
                    key: "Hello", "student_id": "S1", "emotion": "Calm", "generate_audio": False,
                })
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(data["user_text"], "Hello")
                self.assertTrue(data["bot_text"])
                self.assertIsNone(data["bot_audio_url"])
                self.assertIsNone(data["user_audio_url"])
                self.assertEqual(data["user_emotion"], "Calm")
                self.assertEqual(data["response_language"], "english")
        self.assertEqual(self.client.post("/api/14/text", json={"message": " "}).status_code, 400)

    def test_settings_default_and_chat_voice(self):
        self.student["preferred_voice"] = None
        response = self.client.get("/api/student/S1/voice-preference")
        self.assertEqual(response.json(), {"student_id": "S1", "preferred_voice": "Lekha"})
        with patch.object(chat_service, "synthesize_speech", return_value=True) as synth:
            response = self.client.post("/api/14/text", json={"message": "Hello", "emotion": "Calm"})
            self.assertIsNone(synth.call_args.kwargs["preferred_voice"])
            self.assertTrue(response.json()["bot_audio_url"].startswith("/static/audio/bot_"))

    def test_voice_stream_and_single_response(self):
        files = {"audio_file": ("user_voice.wav", wav_bytes(), "audio/wav")}
        with TemporaryDirectory() as folder, \
                patch.object(voice_service, "AUDIO_DIR", Path(folder)), \
                patch.object(voice_service, "_transcribe", return_value=("Hello", "en")), \
                patch.object(voice_service, "synthesize_speech", return_value=True) as synth:
            response = self.client.post("/api/14/voice", files=files, data={"stream": "true", "emotion": "Calm"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.headers["content-type"], "application/x-ndjson")
            events = [json.loads(line) for line in response.iter_lines()]
            self.assertEqual([event["type"] for event in events], [
                "status", "status", "transcript", "status", "reply_start", "token",
                "reply_complete", "status", "complete",
            ])
            self.assertEqual(events[2]["text"], "Hello")
            data = events[-1]["data"]
            self.assertEqual(events[6]["text"], data["bot_text"])
            self.assertEqual(data["user_text"], "Hello")
            self.assertEqual(data["detected_language"], "en")
            self.assertTrue(data["bot_audio_url"].startswith("/static/audio/bot_"))
            self.assertTrue(data["user_audio_url"].startswith("/static/audio/user_"))
            self.assertEqual(synth.call_args.kwargs["preferred_voice"], "Daniel")
            single = self.client.post("/api/14/voice", files=files).json()
            self.assertEqual(single.keys(), data.keys())
            self.assertEqual(single["bot_text"], data["bot_text"])

    def test_preview_returns_wav_and_test_returns_sample_url(self):
        url = "/api/static/audio/samples/voice.wav"
        with TemporaryDirectory() as folder:
            sample = Path(folder) / "voice.wav"
            sample.write_bytes(wav_bytes())
            with patch.object(tts_service, "synthesize_sample", return_value=(sample, url, 10)):
                preview = self.client.get("/api/voices/preview?voice=Lekha")
                self.assertEqual(preview.headers["content-type"], "audio/wav")
                self.assertEqual(preview.content, sample.read_bytes())
                result = self.client.post("/api/voices/test", json={"voice": "Lekha"})
                self.assertEqual(result.json()["audio_url"], url)
