"""Offline operation must not depend on downloads, proxies or CDN resources."""

import os
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import call, patch

import requests
from fastapi.testclient import TestClient

from FYP2.core import config, ollama
from FYP2.main import app
from FYP2.services.voice import voice_service


class OfflineTests(unittest.TestCase):
    def test_local_addresses_only(self):
        self.assertEqual(config.local_ollama_address("http://localhost:11435/api/generate"),
                         "http://127.0.0.1:11435")
        for url in ("https://example.org/api/generate", "http://localhost.example.org",
                    "http://127.0.0.1@example.org"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                config.local_ollama_address(url)
        self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
        self.assertEqual(os.environ["ANONYMIZED_TELEMETRY"], "false")

    @patch("FYP2.core.ollama.requests.Session")
    def test_missing_and_remote_models_never_receive_prompts(self, session):
        client = session.return_value.__enter__.return_value
        client.get.return_value.json.return_value = {"models": [
            {"name": "local:latest", "size": 100},
            {"name": "remote:cloud", "size": 100},
            {"name": "alias", "size": 100, "remote_host": "https://example.org"},
        ]}
        self.assertEqual(ollama.local_models(), {"local", "local:latest"})
        for model in ("missing", "remote:cloud", "alias"):
            with self.assertRaises(requests.RequestException):
                ollama.post("generate", json={"model": model, "prompt": "test"}, timeout=1)
        client.post.assert_not_called()

    @patch("FYP2.core.ollama.requests.Session")
    def test_no_proxy_or_redirects(self, session):
        client = session.return_value.__enter__.return_value
        client.get.return_value.json.return_value = {"models": [{"name": "local", "size": 2}]}
        client.post.return_value.is_redirect = True
        with self.assertRaises(requests.RequestException):
            ollama.post("embed", json={"model": "local", "input": ["test"]}, timeout=1)
        self.assertFalse(client.trust_env)
        self.assertFalse(client.get.call_args.kwargs["allow_redirects"])
        self.assertFalse(client.post.call_args.kwargs["allow_redirects"])
        self.assertEqual(client.post.call_args.args[0], config.LOCAL_OLLAMA + "/api/embed")

    @patch("whisper.load_model")
    def test_whisper_strict_offline_mode(self, load):
        with TemporaryDirectory() as folder, patch.multiple(
            voice_service, WHISPER_CACHE_DIR=Path(folder), STT_BACKEND="openai-whisper",
            WHISPER_MODEL="base", ALLOW_WHISPER_DOWNLOAD=False,
        ):
            voice_service.get_stt_model.cache_clear()
            self.addCleanup(voice_service.get_stt_model.cache_clear)
            with self.assertRaises(FileNotFoundError):
                voice_service.get_stt_model()
            load.assert_not_called()
            checkpoint = Path(folder) / "base.pt"
            checkpoint.touch()
            voice_service.get_stt_model()
            load.assert_called_once_with(str(checkpoint.resolve()))

    @patch("whisper.load_model")
    def test_whisper_download_only_when_missing(self, load):
        with TemporaryDirectory() as folder, patch.multiple(
            voice_service, WHISPER_CACHE_DIR=Path(folder), STT_BACKEND="openai-whisper",
            WHISPER_MODEL="base", ALLOW_WHISPER_DOWNLOAD=True,
        ):
            voice_service.get_stt_model.cache_clear()
            self.addCleanup(voice_service.get_stt_model.cache_clear)
            voice_service.get_stt_model()
            voice_service.get_stt_model()
            load.assert_called_once_with("base", download_root=folder)

            checkpoint = Path(folder) / "base.pt"
            checkpoint.touch()
            voice_service.get_stt_model.cache_clear()
            voice_service.get_stt_model()
            self.assertEqual(load.call_args, call(str(checkpoint.resolve())))

    @patch("whisper.load_model")
    @patch.object(voice_service, "_load_faster_whisper")
    def test_faster_whisper_checks_both_caches_before_download(self, faster, load):
        with TemporaryDirectory() as folder, patch.multiple(
            voice_service, WHISPER_CACHE_DIR=Path(folder), STT_BACKEND="faster-whisper",
            DEVICE="cpu", WHISPER_MODEL="base", ALLOW_WHISPER_DOWNLOAD=True,
        ):
            voice_service.get_stt_model.cache_clear()
            self.addCleanup(voice_service.get_stt_model.cache_clear)
            faster.side_effect = [FileNotFoundError(), "downloaded", FileNotFoundError()]
            voice_service.get_stt_model()
            self.assertEqual(faster.call_args_list, [call(local_only=True), call(local_only=False)])
            load.assert_not_called()

            checkpoint = Path(folder) / "base.pt"
            checkpoint.touch()
            voice_service.get_stt_model.cache_clear()
            voice_service.get_stt_model()
            self.assertEqual(faster.call_args, call(local_only=True))
            load.assert_called_once_with(str(checkpoint.resolve()))

    def test_offline_pages_use_local_files(self):
        client = TestClient(app)
        self.addCleanup(client.close)
        for page in ("/docs", "/redoc", "/api/voices/tester", "/api/teacher/167/query-trends/dashboard"):
            with self.subTest(page=page):
                response = client.get(page)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("https://", response.text)
                for asset in re.findall(r'(?:href|src)="(/api/static/docs/[^"]+)"', response.text):
                    self.assertEqual(client.get(asset).status_code, 200)
        self.assertIn('"validatorUrl": null', client.get("/docs").text)
        script = client.get("/api/static/docs/redoc/redoc.standalone.js")
        self.assertNotIn("cdn.redoc.ly/redoc/logo-mini.svg", script.text)
