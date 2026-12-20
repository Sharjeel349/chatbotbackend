"""All publish operations use a temporary knowledge file."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from FYP2.api import policy_routes
from FYP2.services import auth_service
from FYP2.services.chatbot import knowledge_service as knowledge, policy_service as policies
from FYP2.services.chatbot.chat_service import prepare_reply


class PolicyManagementTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        publish_file = patch.object(policies, "PUBLISHED", Path(folder.name) / "published.json")
        publish_file.start()
        self.addCleanup(publish_file.stop)

        # Publish now runs indexing too. Keep every test away from the real index and Ollama.
        client = patch("chromadb.PersistentClient")
        self.collection = client.start().return_value.get_or_create_collection.return_value
        self.addCleanup(client.stop)
        old = knowledge.get_knowledge_sections()
        self.collection.get.return_value = {"ids": [f"sec_{i}" for i in range(len(old))], "documents": old}
        self.collection.count.return_value = len(old)
        self.collection.query.return_value = {"documents": [[]]}
        embed = patch.object(knowledge, "_get_local_embedding", return_value=[0.1])
        self.embed = embed.start()
        self.addCleanup(embed.stop)
        knowledge.get_chroma_collection.cache_clear()
        self.addCleanup(knowledge.get_chroma_collection.cache_clear)
        app = FastAPI()
        app.include_router(policy_routes.router)
        self.client = TestClient(app)
        self.path = "/api/admin/policies"
        self.admin = self.headers("admin")
        self.draft = {"title": "Library Borrowing Policy", "content": "Borrow up to three books.",
                      "roman_urdu": "Teen kitaabein le sakte hain."}

    def headers(self, role):
        token = auth_service.start_report_session(role)
        self.addCleanup(auth_service.end_report_session, token)
        return {"Authorization": "Bearer " + token}

    def create(self):
        result = self.client.post(self.path, headers=self.admin, json=self.draft)
        self.assertEqual(result.status_code, 201, result.text)
        return result.json()

    def test_admin_only_on_every_operation(self):
        for headers, expected in [({}, 401), (self.headers("teacher"), 403), (self.headers("student"), 403)]:
            self.assertEqual(self.client.get(self.path, headers=headers).status_code, expected)
            self.assertEqual(self.client.post(self.path, headers=headers, json=self.draft).status_code, expected)
            result = self.client.put(self.path + "/fee-refund-policy", headers=headers,
                                     json={**self.draft, "revision": 0})
            self.assertEqual(result.status_code, expected)
        self.assertFalse(policies.PUBLISHED.exists())
        self.embed.assert_not_called()

    def test_editor_shows_student_policies_only(self):
        response = self.client.get(self.path, headers=self.admin)
        self.assertEqual(response.headers["cache-control"], "no-store")
        titles = {row["title"] for row in response.json()}
        self.assertIn("Fee Refund Policy", titles)
        self.assertIn("Semester Freeze Policy", titles)
        self.assertNotIn("Student-specific answers", titles)
        self.assertNotIn("Teacher statistics", titles)
        self.assertFalse(policies.PUBLISHED.exists())

    def test_new_policy_is_available_in_both_languages_and_in_search(self):
        saved = self.create()
        self.assertEqual(saved["revision"], 1)
        self.assertEqual(json.loads(policies.PUBLISHED.read_text()), [saved])
        for language, expected in [("english", self.draft["content"]), ("roman_urdu", self.draft["roman_urdu"])]:
            reply, prompt, model = prepare_reply(
                {"query": "What is the library borrowing policy?", "language": language}, {}, 0)
            self.assertIn(expected, reply)
            self.assertIsNone(prompt)
            self.assertIsNone(model)
        self.assertIn(saved["content"], knowledge.lexical_search("library books"))

    def test_republish_updates_search_and_prompt_without_restart_or_embeddings(self):
        saved = self.create()
        with patch.object(knowledge, "get_chroma_collection", return_value=None):
            self.assertIn("three books", knowledge.retrieve_knowledge("library books"))
            saved["content"] = "Borrow up to four books."
            saved["roman_urdu"] = ""
            response = self.client.put(self.path + "/" + saved["id"], headers=self.admin, json=saved)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["revision"], 2)
            _, prompt, _ = prepare_reply({"query": "How many library books can I borrow?"}, {}, 0)
            self.assertIn("four books", prompt)
            self.assertNotIn("three books", prompt)
            self.assertNotIn("Teen kitaabein", prompt)
            rows = self.client.get(self.path, headers=self.admin).json()
            self.assertEqual([p for p in rows if p["id"] == saved["id"]], [response.json()])

    def test_builtin_edits_reach_instant_answers_even_after_rename(self):
        for key, query in [
            ("fee-refund-policy", "Can I get my fee refunded?"),
            ("scholarship-policy-tuition-discounts-and-financial-aid", "Any scholarships?"),
            ("semester-freeze-policy", "Can I freeze my semester?"),
            ("course-drop-and-course-withdrawal-policy", "Course drop policy kya hai?"),
            ("minimum-cumulative-cgpa-progression-requirements", "har semester mein kitna cgpa chahiye"),
        ]:
            with self.subTest(policy=key):
                edit = {"title": f"Revised {key}", "content": "Updated " + key, "revision": 0}
                result = self.client.put(self.path + "/" + key, headers=self.admin, json=edit)
                self.assertEqual(result.status_code, 200, result.text)
                reply, _, _ = prepare_reply({"query": query, "language": "roman_urdu"}, {}, 0)
                self.assertIn(edit["content"], reply)
                self.assertNotIn("2 hafton", reply)
                self.assertNotIn("2.50", reply)

    def test_duplicate_titles_invalid_data_and_stale_writes_do_not_overwrite(self):
        first = self.create()
        for change, status in [({"title": "  library   borrowing POLICY "}, 409),
                               ({"title": "Fee Refund Policy"}, 409), ({"title": "One\nTwo"}, 422),
                               ({"title": " "}, 422), ({"content": ""}, 422), ({"content": "a"*1501}, 422)]:
            result = self.client.post(self.path, headers=self.admin, json={**self.draft, **change})
            self.assertEqual(result.status_code, status)
        for key, status in [(first["id"], 409), ("unknown", 404)]:
            result = self.client.put(self.path + "/" + key, headers=self.admin,
                                     json={**self.draft, "revision": 0, "content": "stale"})
            self.assertEqual(result.status_code, status)
        self.assertEqual(json.loads(policies.PUBLISHED.read_text()), [first])
        self.embed.assert_called_once()

    def test_personal_replies_keep_student_records_and_drop_outdated_limits(self):
        for key, question, old_rule in [
            ("degree-duration-and-maximum-semesters", "Can I complete my degree?", "12 semesters"),
            ("minimum-cumulative-cgpa-progression-requirements", "What is my CGPA?", "2.50"),
        ]:
            edit = {"title": key, "content": "See the revised table.", "revision": 0}
            response = self.client.put(self.path + "/" + key, headers=self.admin, json=edit)
            self.assertEqual(response.status_code, 200)
            state = {"query": question, "profile": {"cgpa": 3.16, "semester": "7"}}
            answer, _, _ = prepare_reply(state, {}, 0)
            self.assertIn("3.16", answer)
            self.assertIn(edit["content"], answer)
            self.assertNotIn(old_rule, answer)

    def test_create_embeds_only_the_new_policy_before_any_question(self):
        previous = knowledge.get_knowledge_sections()
        saved = self.create()
        text = f"## {saved['title']}\n{saved['content']}\n\n### Roman Urdu\n{saved['roman_urdu']}"
        self.assertEqual(knowledge.get_knowledge_sections(), previous + [text])
        self.embed.assert_called_once_with(text)
        self.collection.upsert.assert_called_once()
        indexed = self.collection.upsert.call_args.kwargs
        self.assertEqual(indexed["ids"], [f"sec_{len(previous)}"])
        self.assertEqual(indexed["documents"], [text])
        self.assertEqual(indexed["embeddings"], [[0.1]])

    def test_edit_refreshes_warm_index_before_next_search(self):
        knowledge.retrieve_knowledge("attendance")
        self.collection.upsert.assert_not_called()
        self.embed.reset_mock()
        edit = {"title": "Attendance Policy", "content": "Revised attendance requirement.", "revision": 0}
        result = self.client.put(self.path + "/attendance-policy-and-leave-rules", headers=self.admin, json=edit)
        self.assertEqual(result.status_code, 200)
        self.embed.assert_called_once_with("## Attendance Policy\nRevised attendance requirement.")
        self.collection.upsert.assert_called_once()
        self.embed.reset_mock()
        self.assertIn(edit["content"], knowledge.retrieve_knowledge("attendance"))
        self.embed.assert_called_once_with("attendance")
        self.collection.upsert.assert_called_once()

    def test_while_indexing_search_uses_latest_text_without_waiting(self):
        def embedding(text):
            self.assertIn("three books", knowledge.retrieve_knowledge("library books"))
            return [0.1]

        self.embed.side_effect = embedding
        self.create()
        self.embed.assert_called_once()
        self.collection.upsert.assert_called_once()

    def test_model_outage_preserves_publish_and_recovers_without_restart(self):
        self.embed.return_value = None
        saved = self.create()
        self.embed.assert_called_once()
        self.collection.upsert.assert_not_called()
        self.assertIn(saved["content"], knowledge.retrieve_knowledge("library books"))

        self.embed.return_value = [0.1]
        knowledge.retrieve_knowledge("library books")
        self.collection.upsert.assert_called_once()
