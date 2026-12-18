import unittest
from unittest.mock import MagicMock
from FYP2.services import teacher_service
from FYP2.services.analytics import stress_service


class TestTeacherService(unittest.TestCase):
    def test_normalize_cognitive_state(self):
        self.assertEqual(stress_service._normalize_cognitive_state("CALM"), "Calm")
        self.assertEqual(stress_service._normalize_cognitive_state("calm"), "Calm")
        self.assertEqual(stress_service._normalize_cognitive_state("FOCUSED"), "Focused")
        self.assertEqual(stress_service._normalize_cognitive_state("attentive"), "Focused")
        self.assertEqual(stress_service._normalize_cognitive_state("MILD STRESS"), "Mild Stress")
        self.assertEqual(stress_service._normalize_cognitive_state("moderate stress"), "Moderate Stress")
        self.assertEqual(stress_service._normalize_cognitive_state("severe stress"), "Severe Stress")
        self.assertEqual(stress_service._normalize_cognitive_state("STRESSED"), "Stressed")
        self.assertEqual(stress_service._normalize_cognitive_state("Neutral"), "Neutral")
        self.assertEqual(stress_service._normalize_cognitive_state(None), "Neutral")

    def test_get_semester_number(self):
        self.assertEqual(teacher_service._get_semester_number("6th"), 6)
        self.assertEqual(teacher_service._get_semester_number("Semester 4"), 4)
        self.assertEqual(teacher_service._get_semester_number("3"), 3)
        self.assertEqual(teacher_service._get_semester_number("None"), 1)

    def test_get_eeg_cognitive_analytics_mock(self):
        mock_conn = MagicMock()
        mock_cur = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        # First query (EEG_State counts)
        # Second query (chat_message emotion counts)
        # Third query (combined recent telemetry)
        mock_cur.fetchall.side_effect = [
            [{"state": "CALM", "count": 10}, {"state": "Neutral", "count": 10}],
            [{"state": "Focused", "count": 5}, {"state": "Mild Stress", "count": 5}],
            [
                {
                    "student_name": "Test Student",
                    "student_sid": "2023-ARID-0001",
                    "course": "Advising",
                    "timestamp": None,
                    "state": "Calm",
                }
            ],
        ]

        result = stress_service.get_eeg_cognitive_analytics(1, mock_conn)
        self.assertEqual(result["total_evaluations"], 30)
        self.assertIn("Calm", result["mind_state_percentages"])
        self.assertIn("Focused", result["mind_state_percentages"])
        self.assertIn("Mild Stress", result["mind_state_percentages"])
        self.assertIn("Stressed", result["mind_state_percentages"])
        self.assertEqual(len(result["recent_eeg_records"]), 1)
        self.assertEqual(result["recent_eeg_records"][0]["state"], "Calm")
        self.assertTrue(len(result["insights"]) > 0)
        executed_sql = " ".join(str(call.args[0]) for call in mock_cur.execute.call_args_list)
        self.assertIn("DISTINCT ON (student_sid)", executed_sql)
        self.assertIn("advisor_id", executed_sql)

    def test_get_subject_wise_stress_mock(self):
        from datetime import datetime
        from decimal import Decimal

        mock_conn = MagicMock()
        mock_cur = MagicMock()
        mock_conn.cursor.return_value = mock_cur
        now = datetime(2026, 12, 14, 12, 0, 0)

        mock_cur.fetchall.return_value = [
            {
                "course_id": "CSC-102",
                "course_title": "OBJECT ORIENTED PROGRAMMING",
                "student_id": "TEST-A",
                "student_name": "Student A",
                "cgpa": Decimal("3.07"),
                "semester": "8",
                "section_code": "A",
                "stress_messages_count": 3,
                "latest_stress_at": now,
                "latest_emotion": "STRESSED",
            },
            {
                "course_id": "CSC-102",
                "course_title": "OBJECT ORIENTED PROGRAMMING",
                "student_id": "TEST-B",
                "student_name": "Student B",
                "cgpa": Decimal("3.86"),
                "semester": "8",
                "section_code": "A",
                "stress_messages_count": 1,
                "latest_stress_at": now,
                "latest_emotion": "Severe Stress",
            },
            {
                "course_id": "CSC-499",
                "course_title": "FINAL YEAR PROJECT-II",
                "student_id": "TEST-C",
                "student_name": "Student C",
                "cgpa": Decimal("3.83"),
                "semester": "8",
                "section_code": "A",
                "stress_messages_count": 2,
                "latest_stress_at": now,
                "latest_emotion": "Moderate Stress",
            },
        ]

        result = stress_service.get_subject_wise_stress(167, None, "all", mock_conn)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["course_id"], "CSC-102")
        self.assertEqual(result[0]["stressed_students_count"], 2)
        self.assertEqual(result[0]["stress_messages_count"], 4)
        self.assertEqual(len(result[0]["students"]), 2)
        self.assertEqual(result[0]["students"][0]["cgpa"], 3.07)
        self.assertEqual(result[1]["course_id"], "CSC-499")
        self.assertEqual(result[1]["stressed_students_count"], 1)

    def test_get_teacher_courses_includes_stressed_count(self):
        mock_conn = MagicMock()
        mock_cur = MagicMock()
        mock_conn.cursor.return_value = mock_cur

        mock_cur.fetchall.side_effect = [
            [
                {
                    "offering_id": 10,
                    "course_id": "CSC-102",
                    "course_title": "OBJECT ORIENTED PROGRAMMING",
                    "credit_hours": 4,
                    "session": "2026SM",
                    "section_code": "A",
                    "enrolled_count": 40,
                }
            ],
            [{"course_id": "CSC-102", "stressed_students_count": 5}],
            [
                {"course_id": "CSC-102", "section_code": "A", "grade": "A", "count": 10},
                {"course_id": "CSC-102", "section_code": "A", "grade": "F", "count": 4},
            ],
        ]

        offerings = teacher_service.get_teacher_courses(167, mock_conn)
        self.assertEqual(len(offerings), 1)
        self.assertEqual(offerings[0]["stressed_students_count"], 5)
        self.assertEqual(offerings[0]["grade_distribution"], {"A": 10, "F": 4})

        # Verify advisor scoping is applied across queries
        executed_sql = " ".join(str(call.args[0]) for call in mock_cur.execute.call_args_list)
        self.assertIn("cs.advisor_id", executed_sql)


if __name__ == "__main__":
    unittest.main()

