"""Run separately from the chat tests so scikit-learn and PyTorch stay isolated."""

import unittest
from unittest.mock import patch

from FYP2.scripts import discover_topics as discovery


class DiscoveryTests(unittest.TestCase):
    questions = [
        "campus bus routes", "bus timetable", "bus stops",
        "scholarship eligibility", "apply scholarship", "scholarship deadline",
    ]

    def test_clean_question(self):
        query = "Ali 2023-ARID-1234 ali@example.com ka scholarship form?"
        self.assertEqual(discovery.clean_question(query, {"ali"}), "scholarship form")

    @patch.object(discovery, "embeddings")
    def test_wait_for_enough_phrases(self, embed):
        self.assertEqual(discovery.discover_labels(["transport", "bus"]), ({}, "waiting"))
        embed.assert_not_called()

    @patch.object(discovery.ollama, "post")
    def test_embeddings_group_unseen_topics(self, post):
        post.return_value.json.return_value = {"embeddings": [[1, 0]] * 3 + [[0, 1]] * 3}
        labels, method = discovery.discover_labels(self.questions)
        self.assertEqual(method, "nomic-embed-text")
        self.assertEqual(set(labels.values()), {"Scholarships", "Bus service"})
        self.assertEqual(len(labels), 6)

    @patch.object(discovery, "embeddings", return_value=None)
    def test_offline_fallback_and_unrelated_questions(self, embed):
        labels, method = discovery.discover_labels(self.questions)
        self.assertEqual(method, "tf-idf")
        self.assertEqual(set(labels.values()), {"Scholarships", "Bus service"})
        labels, _ = discovery.discover_labels(["parking", "health", "music", "summer", "clubs", "travel"])
        self.assertEqual(labels, {})
