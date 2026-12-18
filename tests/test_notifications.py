import unittest
from FYP2.core.database import get_connection
from FYP2.services import notification_service


class NotificationServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = get_connection()
        cls.addClassCleanup(cls.conn.close)
        cls.cur = cls.conn.cursor()

        # Use private notification tables while reading the existing advisor assignments.
        cls.cur.execute("SET search_path TO pg_temp")
        notification_service.ensure_notifications_tables_exist(cls.conn)
        for table in ("student_notification", "student_notification_read"):
            cls.cur.execute("SELECT to_regclass(%s) AS name", ("pg_temp." + table,))
            if cls.cur.fetchone()["name"] is None:
                raise RuntimeError("Could not create temporary notification tables")
        cls.cur.execute("SET search_path TO pg_temp, public")
        cls.conn.commit()

    def test_direct_and_broadcast_notifications(self):
        test_student_a = "2023-ARID-TEST-A"
        test_student_b = "2023-ARID-TEST-B"

        # 1. Create a meeting notification for student A
        notif_meeting = notification_service.create_notification(
            student_id=test_student_a,
            teacher_id=15,
            title="TEST_Meeting with Advisor",
            message="Meeting regarding course prerequisites",
            notification_type="meeting",
            meeting_time="Tomorrow 10:00 AM",
            location="Room 302",
            teacher_name="Dr. Advisor",
            db_conn=self.conn,
        )
        self.assertIsNotNone(notif_meeting.get("notification_id"))
        self.assertEqual(notif_meeting["student_id"], test_student_a)
        self.assertEqual(notif_meeting["notification_type"], "meeting")

        # 2. Create a system-wide campus broadcast notification (student_id = None, teacher_id = None)
        notif_broadcast = notification_service.create_notification(
            student_id=None,
            teacher_id=None,
            title="TEST_Campus Announcement",
            message="Midterm exams scheduled next week",
            notification_type="broadcast",
            db_conn=self.conn,
        )
        self.assertIsNotNone(notif_broadcast.get("notification_id"))
        self.assertIsNone(notif_broadcast["student_id"])

        # 3. Check unread count for Student A (should see at least meeting + broadcast = 2)
        count_a = notification_service.get_student_unread_count(test_student_a, self.conn)
        self.assertGreaterEqual(count_a, 2)

        # 4. Student B should only see broadcast (not Student A's meeting)
        notifs_b = notification_service.get_student_notifications(test_student_b, unread_only=True, db_conn=self.conn)
        b_ids = [n["notification_id"] for n in notifs_b]
        self.assertIn(notif_broadcast["notification_id"], b_ids)
        self.assertNotIn(notif_meeting["notification_id"], b_ids)

        # 5. Student A marks the meeting as read
        ok = notification_service.mark_notification_as_read(test_student_a, notif_meeting["notification_id"], self.conn)
        self.assertTrue(ok)

        # 6. Verify that meeting notification NO LONGER appears for Student A in unread list
        notifs_a = notification_service.get_student_notifications(test_student_a, unread_only=True, db_conn=self.conn)
        a_ids = [n["notification_id"] for n in notifs_a]
        self.assertNotIn(notif_meeting["notification_id"], a_ids)

        # 7. Mark all remaining read for Student A
        notification_service.mark_all_as_read(test_student_a, self.conn)
        final_count_a = notification_service.get_student_unread_count(test_student_a, self.conn)
        self.assertEqual(final_count_a, 0)

        # Student B should still have the broadcast unread
        count_b = notification_service.get_student_unread_count(test_student_b, self.conn)
        self.assertGreaterEqual(count_b, 1)

    def test_advisor_broadcast_scoped_to_class_only(self):
        self.cur.execute(
            """
            SELECT sec.advisor_id, MIN(st.sid) AS sid
            FROM student st
            JOIN class_section sec ON st.section_id = sec.section_id
            WHERE sec.advisor_id IN (166, 167)
            GROUP BY sec.advisor_id
            """
        )
        advisees = {row["advisor_id"]: row["sid"] for row in self.cur.fetchall()}
        self.assertEqual(set(advisees), {166, 167})
        advisee_167 = advisees[167]
        advisee_166 = advisees[166]

        notif_adv = notification_service.create_notification(
            student_id=None,
            teacher_id=167,
            title="TEST_Advisor 167 Class Notice",
            message="Mandatory Section A advising check-in tomorrow",
            notification_type="broadcast",
            db_conn=self.conn,
        )
        nid = notif_adv["notification_id"]

        notifs_167 = notification_service.get_student_notifications(advisee_167, unread_only=True, db_conn=self.conn)
        notifs_166 = notification_service.get_student_notifications(advisee_166, unread_only=True, db_conn=self.conn)

        self.assertIn(nid, [n["notification_id"] for n in notifs_167])
        self.assertNotIn(nid, [n["notification_id"] for n in notifs_166])

        # Clean read state if any & ensure unread count does not include another advisor's broadcast
        notifs_166_all = notification_service.get_student_notifications(advisee_166, unread_only=False, db_conn=self.conn)
        self.assertNotIn(nid, [n["notification_id"] for n in notifs_166_all])


if __name__ == "__main__":
    unittest.main()
