# Old Teacher / Instructor-Scoped & Global Analytics Queries (Archive)

This file archives the **previous ("old") SQL queries and service logic** from `FYP2/services/teacher_service.py` before switching the **Advisor Portal** to be strictly scoped to the **logged-in Advisor's class students (`Class_Section.advisor_id = %s`)**.

---

## 1. Old `get_teacher_courses` (Showed Courses *Taught* by Instructor Instead of Advisor's Class Courses)

Previously queried `Course_Offering WHERE co.teacher_id = %s` (courses the teacher taught to any section) and counted stressed students globally across all students:

```python
def get_teacher_courses(teacher_id: int, db_conn) -> List[Dict[str, Any]]:
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT
                co.offering_id,
                c.course_id,
                c.title AS course_title,
                c.credit_hours,
                co.session,
                cs.section_code,
                COUNT(e.enrolment_id) AS enrolled_count
            FROM Course_Offering co
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            JOIN Class_Section cs ON co.section_id = cs.section_id
            LEFT JOIN Enrolment e ON co.offering_id = e.offering_id
            WHERE co.teacher_id = %s
            GROUP BY co.offering_id, c.course_id, c.title, c.credit_hours, co.session, cs.section_code
            ORDER BY co.session DESC, c.title ASC;
            """,
            (teacher_id,),
        )
        offerings = cur.fetchall()

        course_ids = list({off["course_id"] for off in offerings if off.get("course_id")})
        stress_count_map: Dict[str, int] = {}
        if course_ids:
            cur.execute(
                """
                SELECT cm.course_id, COUNT(DISTINCT sess.student_id) AS stressed_students_count
                FROM Chat_Message cm
                JOIN Chat_Session sess ON cm.session_id = sess.session_id
                WHERE cm.sender = 'User'
                  AND cm.course_id = ANY(%s)
                  AND cm.emotion IS NOT NULL
                  AND UPPER(cm.emotion) LIKE '%%STRESS%%'
                GROUP BY cm.course_id;
                """,
                (course_ids,),
            )
            for s_row in cur.fetchall():
                stress_count_map[s_row["course_id"]] = int(s_row["stressed_students_count"] or 0)

        for off in offerings:
            cur.execute(
                """
                SELECT grade, COUNT(*) AS count
                FROM Enrolment
                WHERE offering_id = %s AND grade IS NOT NULL
                GROUP BY grade;
                """,
                (off["offering_id"],),
            )
            dist_rows = cur.fetchall()
            off["grade_distribution"] = {r["grade"]: r["count"] for r in dist_rows}
            off["stressed_students_count"] = stress_count_map.get(off["course_id"], 0)

        return offerings
    finally:
        cur.close()
```

---

## 2. Old `get_eeg_cognitive_analytics` (Global Across All Students — No `advisor_id` Filter)

Previously aggregated `EEG_State` and `chat_message` counts across **every student in the university** regardless of `teacher_id`:

```sql
-- 1. Global EEG_State counts
SELECT mind_state AS state, COUNT(*) as count
FROM EEG_State
WHERE mind_state IS NOT NULL
GROUP BY mind_state;

-- 2. Global chat_message emotion counts
SELECT emotion AS state, COUNT(*) as count
FROM chat_message
WHERE emotion IS NOT NULL AND emotion <> ''
GROUP BY emotion;

-- 3. Global recent student telemetry records
SELECT student_name, student_sid, course, timestamp, state
FROM (
    SELECT
        u.name AS student_name,
        s.sid AS student_sid,
        COALESCE(cs.title, 'EEG Telemetry') AS course,
        es.timestamp,
        COALESCE(es.mind_state, 'Neutral') AS state
    FROM eeg_state es
    JOIN chat_session cs ON es.session_id = cs.session_id
    JOIN student s ON cs.student_id = s.sid
    JOIN users u ON s.user_id = u.user_id
    UNION ALL
    SELECT
        u.name AS student_name,
        s.sid AS student_sid,
        COALESCE(cs.title, 'Academic Advising') AS course,
        cm.timestamp,
        COALESCE(cm.emotion, 'Neutral') AS state
    FROM chat_message cm
    JOIN chat_session cs ON cm.session_id = cs.session_id
    JOIN student s ON cs.student_id = s.sid
    JOIN users u ON s.user_id = u.user_id
    WHERE cm.emotion IS NOT NULL AND cm.emotion <> ''
) combined
ORDER BY timestamp DESC
LIMIT 15;
```

---

## 3. Old `get_subject_wise_stress` Default Scope (`scope = "all"`)

Previously defaulted `scope` to `"all"` (all university students) instead of `"advisees"` (`cs.advisor_id = %s`):
- Backend route: `GET /api/teacher/{teacher_id}/subject-stress?scope=all`
- Frontend: `TeacherService.fetchSubjectStress(teacherId: teacherId, courseId: nil, scope: "all")`

---

## 4. Old `get_eeg_cognitive_analytics` Recent Telemetry Query (Repeated Events Per Student)

Previously returned the raw latest 15 events without `DISTINCT ON (student_sid)`, so one active student could fill all 15 rows instead of showing one latest record per student across the class:

```sql
SELECT student_name, student_sid, course, timestamp, state
FROM (
    SELECT
        u.name AS student_name,
        s.sid AS student_sid,
        COALESCE(sess.title, 'EEG Telemetry') AS course,
        es.timestamp,
        COALESCE(es.mind_state, 'Neutral') AS state
    FROM eeg_state es
    JOIN chat_session sess ON es.session_id = sess.session_id
    JOIN student s ON sess.student_id = s.sid
    JOIN class_section sec ON s.section_id = sec.section_id
    JOIN users u ON s.user_id = u.user_id
    WHERE sec.advisor_id = %s
    UNION ALL
    SELECT
        u.name AS student_name,
        s.sid AS student_sid,
        COALESCE(cm.course_id, sess.title, 'Academic Advising') AS course,
        cm.timestamp,
        COALESCE(cm.emotion, 'Neutral') AS state
    FROM chat_message cm
    JOIN chat_session sess ON cm.session_id = sess.session_id
    JOIN student s ON sess.student_id = s.sid
    JOIN class_section sec ON s.section_id = sec.section_id
    JOIN users u ON s.user_id = u.user_id
    WHERE sec.advisor_id = %s
      AND cm.sender = 'User'
      AND cm.emotion IS NOT NULL AND cm.emotion <> ''
) combined
ORDER BY timestamp DESC
LIMIT 15;
```

---

## 5. Old Broadcast / Announcement Queries (`notification_service.py` — University-Wide)

Previously, any broadcast (`student_id IS NULL`) matched **every student across the whole university**, without checking whether the student belonged to the broadcasting advisor's `class_section.advisor_id`:

```sql
-- Old get_student_notifications (unread_only=True)
SELECT n.notification_id, n.student_id, n.teacher_id, n.teacher_name,
       n.title, n.message, n.notification_type, n.meeting_time, n.location,
       n.created_at, FALSE AS is_read
FROM student_notification n
LEFT JOIN student_notification_read r
  ON n.notification_id = r.notification_id AND r.student_id = %s
WHERE (n.student_id = %s OR n.student_id IS NULL)
  AND r.read_id IS NULL
ORDER BY n.created_at DESC;

-- Old get_student_notifications (unread_only=False)
SELECT n.notification_id, n.student_id, n.teacher_id, n.teacher_name,
       n.title, n.message, n.notification_type, n.meeting_time, n.location,
       n.created_at,
       (CASE WHEN r.read_id IS NOT NULL THEN TRUE ELSE FALSE END) AS is_read
FROM student_notification n
LEFT JOIN student_notification_read r
  ON n.notification_id = r.notification_id AND r.student_id = %s
WHERE (n.student_id = %s OR n.student_id IS NULL)
ORDER BY n.created_at DESC;

-- Old get_student_unread_count
SELECT COUNT(*) AS count
FROM student_notification n
LEFT JOIN student_notification_read r
  ON n.notification_id = r.notification_id AND r.student_id = %s
WHERE (n.student_id = %s OR n.student_id IS NULL)
  AND r.read_id IS NULL;

-- Old mark_all_as_read
INSERT INTO student_notification_read (notification_id, student_id)
SELECT n.notification_id, %s
FROM student_notification n
LEFT JOIN student_notification_read r
  ON n.notification_id = r.notification_id AND r.student_id = %s
WHERE (n.student_id = %s OR n.student_id IS NULL)
  AND r.read_id IS NULL
ON CONFLICT (notification_id, student_id) DO NOTHING;
```
