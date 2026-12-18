import unittest
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from FYP2.api import teacher_routes
from FYP2.core.database import get_db
from FYP2.services.analytics import strictness_service as service
from FYP2.services.chatbot.advisor_graph import advisor_graph
from FYP2.services.chatbot.intent_service import classify_intent_node
from FYP2.services.voice.roman_urdu_service import response_language


def grades(teacher, band, total, d=0, f=0, course="CSC-102", a=0, b=0):
    return dict(course_id=course, teacher_id=teacher, band=band, graded=total,
                a_count=a, b_count=b, c_count=total - a - b - d - f, d_count=d, f_count=f)


def offering(course="CSC-102", teacher=1):
    return dict(course_id=course, title="Example subject", teacher_id=teacher,
                teacher_name=f"Teacher {teacher}", sections=["A", "B"])


class StrictnessTests(unittest.TestCase):
    def test_higher_raw_rate_can_still_mean_lower_adjusted_rate(self):
        # Teacher 1 has more low-GPA students, but fewer D/F grades in both bands.
        history = [
            grades(1, 0, 80, d=16, f=16), grades(1, 4, 20, f=1),
            grades(2, 0, 20, f=10), grades(2, 4, 80, d=8),
        ]
        result = service._teacher_stats(1, history)
        self.assertEqual(result["observed_df_rate"], 33)
        self.assertEqual(result["expected_df_rate"], 42)
        self.assertEqual(result["difference_pp"], -9)
        self.assertEqual(result["strictness_level"], "Lower")
        self.assertEqual(service._teacher_stats(2, history)["strictness_level"], "Higher")

    def test_small_gap_is_typical(self):
        result = service._teacher_stats(1, [grades(1, 2, 100, d=13), grades(2, 2, 100, f=10)])
        self.assertEqual(result["strictness_level"], "Typical")

    def test_thin_peer_group_is_excluded_on_both_sides(self):
        history = [
            grades(1, 1, 20, f=20), grades(2, 1, 4),
            grades(1, 3, 20, d=1), grades(2, 3, 20, d=1),
        ]
        result = service._teacher_stats(1, history)
        self.assertEqual(result["total_graded"], 40)
        self.assertEqual(result["comparable_grades"], 20)
        self.assertEqual(result["peer_grades"], 20)
        self.assertEqual(result["difference_pp"], 0)
        self.assertEqual(result["observed_df_rate"], 5)
        self.assertEqual(result["df_rate"], 52.5)

    def test_combined_rate_is_rounded_once_and_includes_unmatched_grades(self):
        history = [grades(1, None, 2, d=1), grades(1, 3, 1, f=1)]
        result = service._teacher_stats(1, history)
        self.assertEqual(result["d_rate"], 33.3)
        self.assertEqual(result["f_rate"], 33.3)
        self.assertEqual(result["df_rate"], 66.7)
        self.assertIsNone(result["observed_df_rate"])

    def test_insufficient_history_never_becomes_a_low_rating(self):
        cases = [
            [],
            [grades(1, 2, 100)],
            [grades(1, None, 100), grades(2, None, 120)],
            [grades(1, 1, 100), grades(2, 3, 100)],
            [grades(1, 1, 19), grades(2, 1, 100)],
            [grades(1, 1, 100), grades(2, 1, 19)],
            [grades(1, 1, 20), grades(1, None, 80), grades(2, 1, 100)],
        ]
        for history in cases:
            with self.subTest(history=history):
                result = service._teacher_stats(1, history)
                self.assertEqual(result["strictness_level"], "Insufficient data")
                self.assertIsNone(result["difference_pp"])
                if not history:
                    self.assertIsNone(result["f_rate"])

    def test_multiple_subjects_keep_separate_histories(self):
        cur = MagicMock()
        cur.fetchall.return_value = [
            grades(1, 2, 100, f=30), grades(2, 2, 100, f=10),
            grades(1, 2, 100, f=10, course="CSC-205"), grades(2, 2, 100, f=30, course="CSC-205"),
        ]
        reports = service._reports(cur, [offering(), offering("CSC-205")])
        self.assertEqual([r["teachers"][0]["strictness_level"] for r in reports], ["Higher", "Lower"])
        self.assertEqual(cur.execute.call_count, 1)


class StrictnessApiTests(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        self.cur = self.db.cursor.return_value.__enter__.return_value
        app = FastAPI()
        app.include_router(teacher_routes.router)
        app.dependency_overrides[get_db] = lambda: self.db
        self.client = TestClient(app)

    def test_picker_keeps_different_codes_for_the_same_title(self):
        title = "OBJECT ORIENTED PROGRAMMING"
        options = [
            {"course_id": "CSC-102", "title": title, "is_active": True},
            {"course_id": "CS-423", "title": title, "is_active": False},
        ]
        self.cur.fetchall.return_value = options
        response = self.client.get("/api/teacher/courses")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), options)
        self.cur.execute.assert_called_once()

    def test_picker_accepts_an_empty_catalog(self):
        self.cur.fetchall.return_value = []
        response = self.client.get("/api/teacher/courses")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [])

    def test_course_lookup_is_exact_and_includes_new_teachers(self):
        self.cur.fetchall.side_effect = [
            [offering(), offering(teacher=3)],
            [grades(1, 2, 20, d=1, f=2), grades(2, 2, 20, f=2)],
        ]
        response = self.client.get("/api/teacher/courses/csc-102/strictness")
        self.assertEqual(response.status_code, 200)
        report = response.json()
        self.assertEqual(report["course_id"], "CSC-102")
        self.assertEqual(self.cur.execute.call_args_list[0].args[1], ("CSC-102",))
        first, new = report["teachers"]
        self.assertEqual(first["total_graded"], 20)
        self.assertEqual(first["sections"], ["A", "B"])
        self.assertEqual(first["strictness_level"], "Higher")
        self.assertEqual(new["strictness_level"], "Insufficient data")
        self.assertIsNone(new["observed_df_rate"])
        for key in ("a_rate", "b_rate", "c_rate", "d_rate", "f_rate", "df_rate"):
            self.assertIsNone(new[key])

    def test_one_teacher_gets_grade_history_without_a_comparison(self):
        self.cur.fetchall.side_effect = [
            [offering("CSC-498")],
            [grades(1, 2, 127, a=17, b=43, d=14, course="CSC-498")],
        ]
        response = self.client.get("/api/teacher/courses/CSC-498/strictness")
        self.assertEqual(response.status_code, 200)
        teacher = response.json()["teachers"][0]
        self.assertEqual(teacher["total_graded"], 127)
        self.assertEqual(teacher["df_rate"], 11)
        self.assertEqual([teacher[g + "_rate"] for g in "abcdf"], [13.4, 33.9, 41.7, 11, 0])
        self.assertIsNone(teacher["observed_df_rate"])
        self.assertIsNone(teacher["expected_df_rate"])
        self.assertIsNone(teacher["difference_pp"])

    def test_missing_course_and_inactive_course(self):
        self.cur.fetchall.return_value = []
        self.cur.fetchone.return_value = None
        self.assertEqual(self.client.get("/api/teacher/courses/CSC-999/strictness").status_code, 404)
        self.cur.fetchone.return_value = {"title": "Inactive subject"}
        response = self.client.get("/api/teacher/courses/CSC-201/strictness")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["teachers"], [])


class StrictnessChatTests(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        cur = MagicMock()
        cur.fetchall.return_value = [grades(1, 1, 30, f=10), grades(2, 1, 30, d=4)]
        self.report = service._reports(cur, [offering()])[0]

    def ask(self, query):
        result = advisor_graph.invoke({
            "query": query, "language": response_language("en", query),
            "student_id": "test-student", "db_conn": self.db,
        })
        self.assertEqual(result["intent"], "teacher_strictness")
        return result["response"]

    def test_policy_strictness_is_not_a_teacher_question(self):
        result = classify_intent_node({"query": "How strict is the attendance policy?"})
        self.assertNotEqual(result["intent"], "teacher_strictness")

    @patch.object(service, "get_current_strictness")
    @patch("FYP2.services.chatbot.course_answers.extract_course_mention", return_value=None)
    def test_general_question_uses_current_enrolments_only(self, extract, current):
        current.return_value = [self.report]
        reply = self.ask("Which of my teachers is the strictest?")
        current.assert_called_once_with("test-student", self.db)
        self.assertIn("CSC-102", reply)
        self.assertIn("Teacher 1", reply)
        self.assertIn("Higher", reply)
        self.assertIn("30 completed grades", reply)
        self.assertIn("A 0%, B 0%, C 66.7%, D 0%, F 33.3%", reply)
        self.assertNotIn("Teacher 2", reply)
        current.return_value = []
        self.assertIn("no current enrolments", self.ask("Which instructor is strict?"))

    @patch.object(service, "get_course_strictness")
    @patch("FYP2.services.chatbot.course_answers.extract_course_mention")
    def test_grade_history_or_no_grades_replaces_missing_level_in_both_languages(self, extract, lookup):
        extract.return_value = {"course_id": "CSC-498"}
        cur = MagicMock()
        cur.fetchall.return_value = [grades(1, None, 127, a=17, b=43, d=14, course="CSC-498")]
        lookup.return_value = service._reports(cur, [offering("CSC-498"), offering("CSC-498", 2)])[0]
        for query, message in [
            ("Who is strict for CSC-498?", "No completed grades yet."),
            ("FYP mein konsa teacher strict hai?", "Abhi tak koi grade record nahi hua."),
        ]:
            reply = self.ask(query)
            self.assertIn("D/F 11%", reply)
            self.assertIn("A 13.4%, B 33.9%, C 41.7%, D 11%, F 0%", reply)
            self.assertIn(message, reply)
            self.assertNotIn("Insufficient data", reply)
            self.assertNotIn("Higher", reply)
            self.assertNotIn("Typical", reply)
            self.assertNotIn("Lower", reply)

    @patch.object(service, "get_course_strictness")
    @patch("FYP2.services.chatbot.course_answers.extract_course_mention")
    def test_named_course_preserves_uppercase_abbreviation(self, extract, lookup):
        extract.return_value = {"course_id": "CSC-205"}
        lookup.return_value = dict(self.report, course_id="CSC-205")
        reply = self.ask("SE mein konsa teacher strict hai?")
        extract.assert_called_once_with("SE mein konsa teacher strict hai?", self.db)
        lookup.assert_called_once_with("CSC-205", self.db)
        self.assertIn("CSC-205", reply)
        self.assertIn("Zyada", reply)
        lookup.return_value = {"course_id": "CSC-205", "teachers": []}
        self.assertIn("No active teachers", self.ask("Who is teaching CSC-205?"))

    @patch.object(service, "get_current_strictness")
    @patch("FYP2.services.chatbot.course_answers.extract_course_mention", return_value=None)
    def test_unknown_code_does_not_fall_back_to_current_subjects(self, extract, current):
        self.assertIn("check the code", self.ask("Who is strict for CSC-999?"))
        current.assert_not_called()
