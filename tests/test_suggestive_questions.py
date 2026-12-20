import unittest
from datetime import date
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from FYP2.api import auth_routes, teacher_routes, notification_routes
from FYP2.core.database import get_db
from FYP2.services import auth_service


class SuggestiveQuestionTests(unittest.TestCase):
    def setUp(self):
        self.db = MagicMock()
        self.cur = self.db.cursor.return_value.__enter__.return_value
        app = FastAPI()
        app.include_router(auth_routes.router)
        app.include_router(teacher_routes.router)
        app.include_router(notification_routes.router)
        app.dependency_overrides[get_db] = lambda: self.db
        self.client = TestClient(app)
        self.path = "/api/teacher/37/suggestive-questions"
        self.overall = "/api/teacher/suggestive-questions"

    def login(self, role="Teacher"):
        user = dict(role=role, teacher_id=37, user_id=91, name="Test user")
        with patch.object(auth_service, "authenticate_user", return_value=user):
            reply = self.client.post("/api/auth/login", json={"email": "test@example.com", "password": "test"})
        self.assertEqual(reply.status_code, 200)
        return reply.json()

    def test_only_assigned_advisor_can_read_identified_questions(self):
        self.assertNotIn("advisor_token", self.login("Student"))
        self.assertEqual(self.client.get(self.path).status_code, 401)
        token = self.login()["advisor_token"]
        headers = {"Authorization": "Bearer " + token}
        self.assertEqual(self.client.get(self.path.replace("/37/", "/38/"), headers=headers).status_code, 403)
        self.assertEqual(self.client.get(self.overall, headers=headers).status_code, 403)
        self.assertEqual(self.client.get(self.overall).status_code, 401)
        with patch.object(auth_service.time, "monotonic", return_value=float("inf")):
            self.assertIsNone(auth_service.report_session(token))
        self.assertEqual(self.client.get(self.path, headers=headers).status_code, 401)
        self.cur.execute.assert_not_called()

    def test_logout_invalidates_question_access(self):
        headers = {"Authorization": "Bearer " + self.login()["advisor_token"]}
        self.assertEqual(self.client.post("/api/auth/logout", headers=headers).status_code, 204)
        self.assertEqual(self.client.get(self.path, headers=headers).status_code, 401)
        self.cur.execute.assert_not_called()

    def test_admin_gets_only_masked_text_and_topic_for_selected_period(self):
        self.cur.fetchall.side_effect = [
            [
                dict(student_id="2024-ARID-0071", topic="semester_freeze_policy", discovered_topic=None,
                     message_text="ALI Khan, 2024 ARID 0071, ali@test.org. Should I freeze my semester?"),
                dict(student_id="ST-22", topic="other", discovered_topic="Scholarships",
                     message_text="Should Sara (ST-22) apply? Call 0300-1234567. My roll no. is 1234"),
            ],
            [dict(sid="2024-ARID-0071", name="Ali Khan"), dict(sid="ST-22", name="Sara")],
        ]
        headers = {"Authorization": "Bearer " + self.login("Admin")["advisor_token"]}
        self.assertEqual(self.client.get(self.path, headers=headers).status_code, 403)
        response = self.client.get(self.overall + "?days=7&end_date=2026-12-20", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertIn("no-store", response.headers["cache-control"])
        first, second = response.json()
        self.assertEqual(set(first), {"topic", "text"})
        self.assertEqual(first["topic"], "Semester freeze")
        self.assertIn("Should I freeze my semester?", first["text"])
        self.assertEqual(second["topic"], "Scholarships")
        self.assertIn("apply?", second["text"])
        for personal in ("ali", "khan", "arid", "0071", "test.org", "sara", "st-22", "1234"):
            self.assertNotIn(personal, response.text.lower())
        sql, params = self.cur.execute.call_args_list[0].args
        for clause in ("cs.advisor_id = %s", "cm.sender = 'User'", "cm.is_suggestive IS TRUE",
                       "cm.topic <> 'excluded'", "cm.timestamp >= %s", "cm.timestamp < %s"):
            self.assertIn(clause, sql)
        self.assertEqual(params, ("overall", None, date(2026, 12, 14), date(2026, 12, 21)))

    def test_advisor_gets_the_author_id_not_an_id_mentioned_in_the_question(self):
        self.cur.fetchall.side_effect = [
            [dict(student_id="ST-22", topic="other", discovered_topic="Ali ST-33",
                  message_text="Should I take the same course as Ali ST-33?")],
            [dict(sid="ST-22", name="Sara"), dict(sid="ST-33", name="Ali")],
        ]
        headers = {"Authorization": "Bearer " + self.login()["advisor_token"]}
        response = self.client.get(self.path + "?days=7&end_date=2026-12-20", headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()[0]["student_id"], "ST-22")
        self.assertNotIn("Ali", response.text)
        self.assertNotIn("ST-33", response.text)
        sql, params = self.cur.execute.call_args_list[0].args
        self.assertIn("cs.advisor_id = %s", sql)
        self.assertEqual(params, ("advisees", 37, date(2026, 12, 14), date(2026, 12, 21)))

    def test_follow_up_requires_current_assignment_and_teacher_login(self):
        advisor = {"Authorization": "Bearer " + self.login()["advisor_token"]}
        admin = {"Authorization": "Bearer " + self.login("Admin")["advisor_token"]}
        self.cur.fetchone.return_value = None
        requests = [
            ("/api/teacher/advisory-notes", {"note_text": "Review prerequisites"}),
            ("/api/notifications", {"title": "Meet", "message": "Discuss courses", "notification_type": "meeting"}),
        ]
        for path, fields in requests:
            body = dict(fields, student_id="ST-22", teacher_id=37)
            self.assertEqual(self.client.post(path, json=body).status_code, 401)
            self.assertEqual(self.client.post(path, headers=admin, json=body).status_code, 403)
            self.assertEqual(self.client.post(path, headers=advisor, json=dict(body, teacher_id=38)).status_code, 403)
            self.assertEqual(self.client.post(path, headers=advisor, json=body).status_code, 403)
            self.assertEqual(self.cur.execute.call_args.args[1], ("ST-22", 37))
        self.db.commit.assert_not_called()

    def test_assigned_teacher_can_save_a_note_and_send_a_meeting_to_the_selected_id(self):
        headers = {"Authorization": "Bearer " + self.login()["advisor_token"]}
        self.cur.fetchone.return_value = {"assigned": True}
        recipient = {"student_id": "ST-22", "teacher_id": 37}
        note = dict(recipient, note_text="Review prerequisites", action_plan="Discuss OOP")
        with patch.object(teacher_routes.teacher_service, "save_advisory_note", return_value=dict(note, note_id=1)) as save:
            response = self.client.post("/api/teacher/advisory-notes", headers=headers, json=note)
            self.assertEqual(response.status_code, 200)
            save.assert_called_once_with(**note, db_conn=self.db)
        meeting = dict(recipient, title="Meet", message="Discuss OOP", notification_type="meeting",
                       meeting_time="10 AM", location="Office")
        result = dict(meeting, notification_id=1, created_at="2026-12-20T09:00:00")
        with patch.object(notification_routes.notification_service, "create_notification", return_value=result) as send:
            response = self.client.post("/api/notifications", headers=headers, json=meeting)
            self.assertEqual(response.status_code, 200)
            send.assert_called_once_with(**meeting, teacher_name=None, db_conn=self.db)
        self.assertEqual(self.cur.execute.call_count, 2)
        for call in self.cur.execute.call_args_list:
            self.assertEqual(call.args[1], ("ST-22", 37))

    def test_empty_list_and_invalid_range(self):
        headers = {"Authorization": "Bearer " + self.login()["advisor_token"]}
        self.cur.fetchall.return_value = []
        self.assertEqual(self.client.get(self.path, headers=headers).json(), [])
        self.cur.execute.assert_called_once()
        self.assertEqual(self.client.get(self.path + "?days=0", headers=headers).status_code, 422)
        self.assertEqual(self.client.get(self.path + "?days=366", headers=headers).status_code, 422)
