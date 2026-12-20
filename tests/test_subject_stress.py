"""Subject stress reports use fictional records in temporary PostgreSQL tables."""

import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from FYP2.api import teacher_routes
from FYP2.core.database import get_connection, get_db
from FYP2.services import auth_service


class SubjectStressTests(unittest.TestCase):
    overall = "/api/teacher/subject-stress"
    advisor = "/api/teacher/17/subject-stress"
    courses = "/api/teacher/17/courses"

    @classmethod
    def setUpClass(cls):
        cls.db = get_connection()
        cls.addClassCleanup(cls.db.close)
        with cls.db.cursor() as cur:
            cur.execute("""
                SET search_path TO pg_temp;
                CREATE TEMP TABLE Users (user_id int, name text);
                CREATE TEMP TABLE Class_Section (section_id int, advisor_id int, semester text, section_code text);
                CREATE TEMP TABLE Student (sid text, user_id int, section_id int, cgpa numeric);
                CREATE TEMP TABLE Course (course_id text, title text);
                CREATE TEMP TABLE Course_Offering (teacher_id int, course_id text);
                CREATE TEMP TABLE Chat_Session (session_id int, student_id text);
                CREATE TEMP TABLE Chat_Message (message_id serial, session_id int, course_id text,
                    sender text, emotion text, timestamp timestamp);
                INSERT INTO Users VALUES (1,'Test One'), (2,'Test Two'), (3,'Test Three');
                INSERT INTO Class_Section VALUES (1,17,'4','A'), (2,18,'5','B');
                INSERT INTO Student VALUES ('T1',1,1,3.1), ('T2',2,2,2.9), ('T3',3,NULL,3.8);
                INSERT INTO Course VALUES ('CS1','Programming'), ('cs1','Programming'), ('CS2','Databases');
                INSERT INTO Course_Offering VALUES (17,'CS1');
                INSERT INTO Chat_Session VALUES (1,'T1'), (2,'T2'), (3,'T3'), (4,'T1');
                INSERT INTO Chat_Message (session_id, course_id, sender, emotion, timestamp) VALUES
                    (1,'CS1','User','Mild Stress','2026-12-14 00:00'),
                    (4,'cs1','User','STRESSED','2026-12-20 23:59:59'),
                    (2,'CS1','User','Moderate Stress','2026-12-16'),
                    (3,'CS1','User','Severe Stress','2026-12-17'),
                    (1,'CS2','User','STRESSED','2026-12-18'),
                    (2,'CS2','User','Stressed','2026-12-13 23:59:59'),
                    (3,'CS2','User','Stressed','2026-11-20'),
                    (3,'CS2','User','Stressed','2026-12-21 00:00'),
                    (2,'CS2','Bot','STRESSED','2026-12-17'),
                    (1,'CS2','User','Calm','2026-12-17'),
                    (2,NULL,'User','STRESSED','2026-12-17'),
                    (2,' ','User','STRESSED','2026-12-17');
            """)
        cls.db.commit()
        cls.app = FastAPI()
        cls.app.include_router(teacher_routes.router)
        cls.app.dependency_overrides[get_db] = lambda: cls.db
        cls.client = TestClient(cls.app)
        cls.addClassCleanup(cls.client.close)

    def login(self, role, teacher_id=None):
        token = auth_service.start_report_session(role, teacher_id)
        self.addCleanup(auth_service.end_report_session, token)
        return {"Authorization": "Bearer " + token}

    def test_admin_counts_distinct_students_by_course_and_nothing_identifying(self):
        result = self.client.get(self.overall + "?days=7&end_date=2026-12-20", headers=self.login("admin"))
        self.assertEqual(result.status_code, 200)
        self.assertIn("no-store", result.headers["cache-control"])
        self.assertEqual(result.json(), [
            {"course_id": "CS1", "course_title": "Programming",
             "stressed_students_count": 3, "stress_messages_count": 4},
            {"course_id": "CS2", "course_title": "Databases",
             "stressed_students_count": 1, "stress_messages_count": 1},
        ])

    def test_periods_empty_and_invalid_dates(self):
        headers = self.login("admin")
        for days, expected in [(7, 1), (30, 2), (90, 3)]:
            result = self.client.get(f"{self.overall}?days={days}&end_date=2026-12-20", headers=headers)
            counts = {item["course_id"]: item["stress_messages_count"] for item in result.json()}
            self.assertEqual(counts["CS2"], expected)
        self.assertEqual(self.client.get(self.overall + "?end_date=2020-01-01", headers=headers).json(), [])
        for param in ["days=0", "days=366", "end_date=invalid"]:
            self.assertEqual(self.client.get(self.overall + "?" + param, headers=headers).status_code, 422)

    def test_advisor_sees_only_assigned_students_even_for_taught_subjects(self):
        headers = self.login("teacher", 17)
        for scope, expected in [("advisees", ["CS1", "CS2"]), ("taught", ["CS1"])]:
            result = self.client.get(self.advisor + "?scope=" + scope, headers=headers)
            self.assertEqual(result.status_code, 200)
            self.assertIn("no-store", result.headers["cache-control"])
            self.assertEqual([row["course_id"] for row in result.json()], expected)
            for row in result.json():
                self.assertEqual([s["student_id"] for s in row["students"]], ["T1"])
        for scope in ["all", "overall", "unknown", ""]:
            self.assertEqual(self.client.get(self.advisor + "?scope=" + scope, headers=headers).status_code, 422)

    def test_report_permissions(self):
        for url in [self.overall, self.advisor, self.courses]:
            self.assertEqual(self.client.get(url).status_code, 401)
            self.assertEqual(self.client.get(url, headers=self.login("student")).status_code, 403)
        self.assertEqual(self.client.get(self.overall, headers=self.login("teacher", 17)).status_code, 403)
        for url in [self.advisor, self.courses]:
            self.assertEqual(self.client.get(url, headers=self.login("admin")).status_code, 403)
            self.assertEqual(self.client.get(url, headers=self.login("teacher", 18)).status_code, 403)
        with patch.object(teacher_routes.teacher_service, "get_teacher_courses", return_value=[]):
            result = self.client.get(self.courses, headers=self.login("teacher", 17))
            self.assertEqual(result.status_code, 200)
            self.assertIn("no-store", result.headers["cache-control"])
