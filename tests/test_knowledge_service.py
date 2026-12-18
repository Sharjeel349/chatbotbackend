import unittest
from unittest.mock import patch

from FYP2.services.chatbot import knowledge_service as knowledge
from FYP2.services.chatbot.chat_service import prepare_reply
from FYP2.services.chatbot.intent_service import classify_intent_node


class KnowledgeTests(unittest.TestCase):
    def test_fee_answers_use_the_policy_text_without_generation(self):
        cases = [
            ("I got 85% in Intermediate. What tuition discount can I get?", "english",
             "up to 40% off tuition fees"),
            ("Is my admission fee refundable on day 16?", "english", "non-refundable"),
            ("Inter mein 90% hain, scholarship kitni milegi?", "roman_urdu", "80% discount"),
            ("Fees wapas mil sakti hain?", "roman_urdu", "Din 16–20"),
        ]
        for query, language, expected in cases:
            with self.subTest(query=query):
                reply, prompt, model = prepare_reply({"query": query, "language": language}, {}, 0)
                self.assertIn(expected, reply)
                self.assertNotIn("### Roman Urdu", reply)
                self.assertIsNone(prompt)
                self.assertIsNone(model)

    def test_course_withdrawal_keeps_its_own_refund_rule(self):
        state = {"query": "Do I get a refund if I withdraw from a course?"}
        self.assertEqual(classify_intent_node(state)["intent"], "course_drop_policy")

    def test_scholarship_and_aid(self):
        for query in ("BIIT scholarships", "Need-based financial aid", "85% pe scholarship milegi?"):
            with self.subTest(query=query):
                text = knowledge.lexical_search(query)
                self.assertIn("Fall 2026 and Spring 2027", text)
                self.assertIn("Intermediate", text)
                self.assertIn("80% off tuition fees", text)
                self.assertIn("up to 40% off tuition fees", text)
                self.assertIn("case-by-case", text)

    def test_fee_refunds_and_installments_are_separate(self):
        for query in ("Are admission fees refundable?", "Fees wapas mil sakti hain?", "فیس واپس"):
            with self.subTest(query=query):
                text = knowledge.lexical_search(query)
                self.assertIn("Section 10.5", text)
                self.assertIn("non-refundable", text)
                for days, refund in (("1–10", "100%"), ("11–15", "80%"), ("16–20", "60%"),
                                     ("21–30", "50%"), ("31 onwards", "no refund")):
                    self.assertRegex(text, days + ".*" + refund)
        self.assertIn("Installment Options", knowledge.lexical_search("Installment policy for tuition fees"))

    @patch("chromadb.PersistentClient")
    @patch.object(knowledge, "_get_local_embedding", return_value=[0.5])
    def test_existing_index_refreshes_inserted_and_moved_sections(self, embed, client):
        collection = client.return_value.get_or_create_collection.return_value
        collection.get.return_value = {"ids": ["sec_0", "sec_1"], "documents": ["A", "B"]}
        sections = ["A", "## Fee Refund Policy", "B"]
        with patch.object(knowledge, "get_knowledge_sections", return_value=sections):
            knowledge.get_chroma_collection.__wrapped__()

        self.assertEqual(embed.call_count, 2)
        self.assertEqual(collection.upsert.call_args.kwargs["ids"], ["sec_1", "sec_2"])
        self.assertEqual(collection.upsert.call_args.kwargs["documents"], sections[1:])
