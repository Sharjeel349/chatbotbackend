import unittest
from datetime import date
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from FYP2.api import auth_routes, teacher_routes
from FYP2.core.database import get_db
from FYP2.services import auth_service
from FYP2.services.analytics import trend_service
from FYP2.services.chatbot import message_service


class TopicTests(unittest.TestCase):
    def test_question_topics(self):
        cases = {
            "Course drop policy kya hai?": "course_drop_policy",
            "Can I drop OOP?": "course_drop_policy",
            "What if I failed courses?": "failed_courses",
            "کیا میرا کوئی کورس فیل ہے": "failed_courses",
            "What is my GPA?": "cgpa",
            "Minimum CGPA required": "cgpa_policy",
            "How do prerequisites work?": "course_prerequisite",
            "kon sa teacher strict hai": "teacher_strictness",
            "Semester freeze kaise karun?": "semester_freeze_policy",
            "Scholarship eligibility?": "other",
            "hello": "excluded",
            "Thanks!": "excluded",
            "Is it raining? What's the weather?": "excluded",
            "[No speech detected]": "excluded",
            "": "excluded",
        }
        for query, topic in cases.items():
            with self.subTest(query=query):
                self.assertEqual(trend_service.classify_topic(query), topic)

    @patch.object(message_service, "resolve_message_course_id", return_value=None)
    def test_text_and_voice_pair_only_labels_student(self, resolve):
        db = MagicMock()
        message_service.save_exchange(1, "Any failed courses?", "Reply", None, None, "Neutral", db)
        question, reply = db.cursor.return_value.execute.call_args_list
        self.assertEqual(question.args[1][-1], "failed_courses")
        self.assertNotIn("topic", reply.args[0])
        db.commit.assert_called_once()

    @patch.object(message_service, "resolve_message_course_id", return_value=None)
    def test_direct_message_topic(self, resolve):
        db = MagicMock()
        cur = db.cursor.return_value
        cur.fetchone.return_value = None
        for sender, label in [("User", "course_drop_policy"), ("Bot", None)]:
            message_service.save_chat_message(1, sender, "drop policy", None, "Calm", db)
            self.assertEqual(cur.execute.call_args.args[1][-1], label)

    def test_backfill_is_repeatable(self):
        db = MagicMock()
        cur = db.cursor.return_value.__enter__.return_value
        cur.fetchone.return_value = {"columns_found": 3}
        cur.fetchall.side_effect = [[{"message_id": 123, "message_text": "My CGPA?"}], []]
        self.assertEqual(trend_service.prepare_topics(db), 1)
        self.assertEqual(trend_service.prepare_topics(db), 0)
        update = cur.executemany.call_args_list[0].args
        self.assertIn("topic IS NULL", update[0])
        self.assertEqual(update[1], [("cgpa", 123)])


class TrendApiTests(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        self.cur = self.db.cursor.return_value.__enter__.return_value
        app = FastAPI()
        app.include_router(auth_routes.router)
        app.include_router(teacher_routes.router)
        app.dependency_overrides[get_db] = lambda: self.db
        self.client = TestClient(app)
        self.path = "/api/teacher/12/query-trends"

    def test_equal_periods_distinct_students_stress_and_discovery(self):
        def message(day, student, topic, suggested=None, stress=False, advice=None):
            return dict(day=date(2026, 12, day), student_id=student, topic=topic,
                        discovered_topic=suggested, stressed=stress, is_suggestive=advice)

        messages = [
            message(7, "student-one", "failed_courses", advice=True),
            message(8, "student-one", "cgpa"),
            message(9, "student-one", "failed_courses", stress=True, advice=True),
            message(9, "student-one", "failed_courses", advice=False),
            message(10, "student-two", "other", "Scholarships", advice=True),
            message(10, "student-two", "other"),
        ]
        self.cur.fetchall.side_effect = [messages, []]
        response = self.client.get(self.path + "?days=2&end_date=2026-12-10")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["scope"], "advisees")
        self.assertEqual(data["teacher_id"], 12)
        self.assertEqual(data["dates"], ["2026-12-09", "2026-12-10"])
        self.assertEqual(data["total_questions"], 4)
        self.assertEqual(data["unique_students"], 2)
        self.assertEqual(data["suggestive_questions"], 2)
        self.assertEqual(data["informational_questions"], 1)
        self.assertEqual(data["pending_questions"], 1)
        topics = {t["topic"]: t for t in data["topics"]}
        failed = topics["Failed courses"]
        self.assertEqual(failed["daily_counts"], [2, 0])
        self.assertEqual(failed["unique_students"], 1)
        self.assertEqual(failed["stress_questions"], 1)
        self.assertEqual(failed["suggestive_questions"], 1)
        self.assertEqual(failed["informational_questions"], 1)
        self.assertEqual(failed["pending_questions"], 0)
        self.assertEqual(failed["change_percent"], 100.0)
        self.assertEqual(topics["Personal GPA and CGPA"]["change_percent"], -100.0)
        self.assertEqual(topics["Other"]["questions"], 1)
        self.assertEqual(topics["Other"]["pending_questions"], 1)
        self.assertEqual(topics["Scholarships"]["source"], "discovered")
        self.assertIsNone(topics["Scholarships"]["change_percent"])
        self.assertNotIn("student-one", response.text)
        sql, params = self.cur.execute.call_args_list[0].args
        self.assertIn("cs.advisor_id = %s", sql)
        self.assertIn("cm.sender = 'User'", sql)
        self.assertNotIn("message_text", sql)
        self.assertEqual(params, ("advisees", 12, date(2026, 12, 7), date(2026, 12, 11)))

    def login(self, role):
        user = dict(role=role, teacher_id=12 if role == "Teacher" else None, user_id=81, name="Test")
        with patch.object(auth_service, "authenticate_user", return_value=user):
            response = self.client.post("/api/auth/login", json={"email": "test@example.com", "password": "test"})
        return {"Authorization": "Bearer " + response.json()["advisor_token"]}

    def test_overall_requires_admin_and_does_not_expose_individual_questions(self):
        path = "/api/teacher/query-trends?scope=overall&days=7&end_date=2026-12-20"
        self.assertEqual(self.client.get(path).status_code, 401)
        self.assertEqual(self.client.get(path, headers=self.login("Teacher")).status_code, 403)
        headers = self.login("Admin")
        self.assertEqual(self.client.get("/api/teacher/12/suggestive-questions", headers=headers).status_code, 403)
        self.cur.execute.assert_not_called()
        self.cur.fetchall.return_value = [
            dict(day=date(2026, 12, 20), student_id=student, topic="failed_courses",
                 discovered_topic=None, stressed=False, is_suggestive=True)
            for student in ("student-one", "student-two")
        ]
        result = self.client.get(path, headers=headers)
        self.assertEqual(result.status_code, 200)
        data = result.json()
        self.assertEqual(data["scope"], "overall")
        self.assertIsNone(data["teacher_id"])
        self.assertEqual(data["unique_students"], 2)
        self.assertEqual(data["suggestive_questions"], 2)
        self.assertNotIn("student-one", result.text)
        sql, params = self.cur.execute.call_args.args
        self.assertNotIn("message_text", sql)
        self.assertEqual(params, ("overall", None, date(2026, 12, 7), date(2026, 12, 21)))
        self.client.post("/api/auth/logout", headers=headers)
        self.assertEqual(self.client.get(path, headers=headers).status_code, 401)

    def test_scope_validation_and_existing_route(self):
        self.cur.fetchall.return_value = []
        self.assertEqual(self.client.get(self.path + "?scope=advisees").json()["teacher_id"], 12)
        self.assertEqual(self.client.get(self.path + "?scope=all").status_code, 422)
        self.assertEqual(self.client.get("/api/teacher/query-trends").status_code, 422)
        self.assertEqual(self.client.get(self.path + "?scope=overall").status_code, 401)
        result = self.client.get(self.path + "?scope=overall", headers=self.login("Admin"))
        self.assertEqual(result.json()["scope"], "overall")
        self.assertIsNone(result.json()["teacher_id"])

    def test_empty_and_invalid_ranges(self):
        self.cur.fetchall.return_value = []
        response = self.client.get(self.path + "?days=7").json()
        self.assertEqual(response["topics"], [])
        self.assertEqual(response["total_questions"], 0)
        for days in (0, 366):
            self.assertEqual(self.client.get(self.path + f"?days={days}").status_code, 422)

    def test_dashboard(self):
        result = self.client.get(self.path + "/dashboard")
        self.assertEqual(result.status_code, 200)
        self.assertIn("Student questions", result.text)
        self.assertIn("Advice-seeking", result.text)
