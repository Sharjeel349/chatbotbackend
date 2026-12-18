"""Student profiles, academic history, current enrolments and saved voice preferences."""

from __future__ import annotations

import logging
from contextlib import closing
from typing import Any, Optional

from FYP2.core.database import row_value, safe_rollback

logger = logging.getLogger(__name__)


def get_student_profile(student_id: str, db_conn):
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT u.name, s.sid AS registration_no, s.cgpa, cs.semester,
                   cs.section_code, tu.name AS advisor_name,
                   t.designation AS advisor_designation
            FROM Student s
            JOIN Users u ON s.user_id = u.user_id
            JOIN Class_Section cs ON s.section_id = cs.section_id
            LEFT JOIN Teacher t ON cs.advisor_id = t.teacher_id
            LEFT JOIN Users tu ON t.user_id = tu.user_id
            WHERE s.sid = %s;
            """,
            (student_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        if isinstance(row, dict):
            return row
        return {
            "name": row[0],
            "registration_no": row[1],
            "cgpa": row[2],
            "semester": row[3],
            "section_code": row[4],
            "advisor_name": row[5],
            "advisor_designation": row[6] if len(row) > 6 else None,
        }
    finally:
        cur.close()


def get_offered_courses(student_id: str, session_name: Optional[str], db_conn):
    cur = db_conn.cursor()
    try:
        # If an explicit session_name is provided (and not the outdated 'Fall 2024' default)
        if session_name and session_name != "Fall 2024":
            query = """
                SELECT DISTINCT ON (c.course_id)
                    c.course_id,
                    c.title,
                    co.session,
                    COALESCE(u_teacher.name, 'Faculty') AS teacher_name,
                    cs.section_code
                FROM Course_Offering co
                JOIN Class_Section cs ON co.section_id = cs.section_id
                JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
                LEFT JOIN Teacher t ON co.teacher_id = t.teacher_id
                LEFT JOIN Users u_teacher ON t.user_id = u_teacher.user_id
                WHERE co.session = %s
                  AND co.section_id IN (
                      SELECT section_id FROM Student WHERE sid = %s
                  )
                ORDER BY c.course_id;
            """
            cur.execute(query, (session_name, student_id))
            results = cur.fetchall()
            if results:
                return results

        # 1. Primary: Show active/ongoing courses the student is currently enrolled in (grade is NULL)
        query = """
            SELECT DISTINCT ON (c.course_id)
                c.course_id,
                c.title,
                co.session,
                COALESCE(u_teacher.name, 'Faculty') AS teacher_name,
                cs.section_code
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Class_Section cs ON co.section_id = cs.section_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            LEFT JOIN Teacher t ON co.teacher_id = t.teacher_id
            LEFT JOIN Users u_teacher ON t.user_id = u_teacher.user_id
            WHERE e.student_id = %s AND e.grade IS NULL
            ORDER BY c.course_id, co.session DESC;
        """
        cur.execute(query, (student_id,))
        enrolled_current = cur.fetchall()
        if enrolled_current:
            return enrolled_current

        # 2. Fallback: Find courses offered for the student's section in the latest session available
        query = """
            SELECT DISTINCT ON (c.course_id)
                c.course_id,
                c.title,
                co.session,
                COALESCE(u_teacher.name, 'Faculty') AS teacher_name,
                cs.section_code
            FROM Student s
            JOIN Class_Section cs ON s.section_id = cs.section_id
            JOIN Course_Offering co ON co.section_id = cs.section_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            LEFT JOIN Teacher t ON co.teacher_id = t.teacher_id
            LEFT JOIN Users u_teacher ON t.user_id = u_teacher.user_id
            WHERE s.sid = %s
              AND co.session = (
                  SELECT session FROM Course_Offering ORDER BY session DESC LIMIT 1
              )
            ORDER BY c.course_id;
        """
        cur.execute(query, (student_id,))
        return cur.fetchall()
    finally:
        cur.close()


def get_failed_courses(student_id: str, db_conn):
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT DISTINCT ON (c.course_id)
                   c.course_id, c.title, c.skill_category, co.session,
                   u_teacher.name AS teacher_name, e.grade
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            LEFT JOIN Teacher t ON co.teacher_id = t.teacher_id
            LEFT JOIN Users u_teacher ON t.user_id = u_teacher.user_id
            WHERE (e.grade = 'F' OR e.grade = 'W') AND e.student_id = %s
              AND c.course_id NOT IN (
                  SELECT co2.course_id
                  FROM Enrolment e2
                  JOIN Course_Offering co2 ON e2.offering_id = co2.offering_id
                  WHERE e2.student_id = %s
                    AND e2.grade IS NOT NULL
                    AND e2.grade NOT IN ('F', 'W', 'I')
              )
            ORDER BY c.course_id, co.session DESC;
            """,
            (student_id, student_id),
        )
        return cur.fetchall()
    finally:
        cur.close()


def get_dropped_courses(student_id: str, db_conn):
    """Keep the student report's fallback for courses with no assigned teacher."""
    courses = get_failed_courses(student_id, db_conn)
    for course in courses:
        if course["teacher_name"] is None:
            course["teacher_name"] = "Faculty"
    return courses


def get_transcript(student_id: str, db_conn, limit: Optional[int] = None):
    """Return the full transcript for the API, or the latest grades for an advisor prompt."""
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT co.session, c.course_id, c.title, c.skill_category,
                   e.grade, c.credit_hours
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            WHERE e.student_id = %s AND e.grade IS NOT NULL
            ORDER BY co.session DESC, c.title ASC
            LIMIT %s;
            """,
            (student_id, limit),
        )
        return cur.fetchall()
    finally:
        cur.close()


def get_freeze_history(student_id: str, db_conn):
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT COUNT(*) FILTER (WHERE status = 'Frozen') AS total_frozen,
                   COUNT(*) AS total_semesters_registered
            FROM Student_Session
            WHERE sid = %s;
            """,
            (student_id,),
        )
        return cur.fetchone()
    finally:
        cur.close()


def get_current_enrollments(student_id: str, db_conn):
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT c.course_id, c.title, c.skill_category,
                   u.name AS teacher_name
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            JOIN Teacher t ON co.teacher_id = t.teacher_id
            JOIN Users u ON t.user_id = u.user_id
            WHERE e.student_id = %s AND e.grade IS NULL;
            """,
            (student_id,),
        )
        return cur.fetchall()
    finally:
        cur.close()


def get_completed_credit_hours(student_id: str, db_conn):
    """Calculates total credit hours earned and degree completion progress based on the student's Scheme of Study."""
    cur = db_conn.cursor()
    try:
        cur.execute("SELECT sos FROM Student WHERE sid = %s;", (student_id,))
        sos_row = cur.fetchone()
        sos = row_value(sos_row, "sos", 0)

        cur.execute(
            """
            SELECT COALESCE(SUM(c.credit_hours), 0) AS completed_credits,
                   COUNT(DISTINCT c.course_id) AS total_passed_courses
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            WHERE e.student_id = %s
              AND e.grade IS NOT NULL
              AND e.grade <> 'F';
            """,
            (student_id,),
        )
        row = cur.fetchone() or {"completed_credits": 0, "total_passed_courses": 0}
        completed_credits = int(row_value(row, "completed_credits", 0, 0))
        total_passed_courses = int(row_value(row, "total_passed_courses", 1, 0))

        # Standard graduation requirement for 4-year BS degree (HEC standard: 134 credits)
        total_sos_credits = 134
        total_sos_courses = 44

        if sos:
            cur.execute(
                """
                SELECT COUNT(*) AS total_courses
                FROM Course
                WHERE sos = %s AND course_type = 'REQUIRED';
                """,
                (sos,),
            )
            sos_stats = cur.fetchone()
            if sos_stats:
                total_sos_courses = int(row_value(sos_stats, "total_courses", 0, 44))

        remaining_credits = max(0, total_sos_credits - completed_credits) if total_sos_credits > 0 else 0
        pct = round(min(100.0, (completed_credits / total_sos_credits * 100)), 1) if total_sos_credits > 0 else 0.0

        return {
            "completed_credits": completed_credits,
            "total_passed_courses": total_passed_courses,
            "student_sos": sos,
            "total_degree_credits": total_sos_credits,
            "total_degree_courses": total_sos_courses,
            "remaining_credits_to_graduate": remaining_credits,
            "degree_progress": f"{pct}%",
        }
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch completed credit hours")
        return {"completed_credits": 0, "total_passed_courses": 0}
    finally:
        cur.close()


def get_improvable_courses(student_id: str, db_conn):
    """Fetches courses with D or F grades that the student is eligible to repeat."""
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT c.course_id, c.title AS course_title, c.credit_hours, e.grade, e.attempt, co.session
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            WHERE e.student_id = %s
              AND e.grade IN ('D', 'F')
            ORDER BY e.grade DESC, c.title ASC;
            """,
            (student_id,),
        )
        return cur.fetchall()
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch improvable courses")
        return []
    finally:
        cur.close()


def get_current_teachers_and_courses(student_id: str, db_conn):
    """Fetches the student's current semester courses along with assigned teacher names and designations."""
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT c.course_id, c.title AS course_title, c.credit_hours,
                   u.name AS teacher_name, t.designation, t.department
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            JOIN Teacher t ON co.teacher_id = t.teacher_id
            JOIN Users u ON t.user_id = u.user_id
            WHERE e.student_id = %s AND e.grade IS NULL
            ORDER BY c.title ASC;
            """,
            (student_id,),
        )
        return cur.fetchall()
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch current teachers and courses")
        return []
    finally:
        cur.close()


def get_student_session_timeline(student_id: str, db_conn):
    """Fetches the student's complete session history (Active, Frozen, Completed)."""
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT session, status
            FROM Student_Session
            WHERE sid = %s
            ORDER BY session_id ASC;
            """,
            (student_id,),
        )
        return cur.fetchall()
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch student session timeline")
        return []
    finally:
        cur.close()


def get_current_semester_load(student_id: str, db_conn):
    """Calculates total enrolled credit hours and course count in the ongoing semester."""
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT COALESCE(SUM(c.credit_hours), 0) AS total_enrolled_credits,
                   COUNT(DISTINCT c.course_id) AS total_enrolled_courses
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            WHERE e.student_id = %s AND e.grade IS NULL;
            """,
            (student_id,),
        )
        row = cur.fetchone()
        return row if row else {"total_enrolled_credits": 0, "total_enrolled_courses": 0}
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch current semester load")
        return {"total_enrolled_credits": 0, "total_enrolled_courses": 0}
    finally:
        cur.close()


def get_student_attempt_warnings(student_id: str, db_conn) -> list[dict[str, Any]]:
    """Tracks student repeat course attempts from enrolment.attempt and flags academic repeat warnings."""
    cur = db_conn.cursor()
    try:
        query = """
            SELECT
                co.course_id,
                c.title AS course_title,
                MAX(e.attempt) AS highest_attempt,
                COUNT(e.enrolment_id) AS total_enrolments,
                ARRAY_AGG(DISTINCT e.grade) FILTER (WHERE e.grade IS NOT NULL) AS recorded_grades,
                BOOL_OR(e.grade IS NOT NULL AND e.grade <> 'F') AS has_passed_course
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            WHERE e.student_id = %s
            GROUP BY co.course_id, c.title
            HAVING MAX(e.attempt) >= 2 OR COUNT(e.enrolment_id) >= 2
            ORDER BY MAX(e.attempt) DESC, c.title ASC;
        """
        cur.execute(query, (student_id,))
        rows = cur.fetchall()
        warnings = []
        for r in rows:
            attempt_num = int(row_value(r, "highest_attempt", 2, 1))
            passed = bool(row_value(r, "has_passed_course", 5, False))
            status = "Passed on Repeat" if passed else "Action Required: Currently Unresolved"
            urgency = "High Warning (3+ attempts)" if attempt_num >= 3 else "Repeat Warning (Attempt 2)"
            warnings.append({
                "course_id": row_value(r, "course_id", 0),
                "course_title": row_value(r, "course_title", 1),
                "attempts": attempt_num,
                "grades": row_value(r, "recorded_grades", 4),
                "status": status,
                "warning_level": urgency,
            })
        return warnings
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch student attempt warnings")
        return []
    finally:
        cur.close()


def update_student_voice_preference(student_id: str, preferred_voice: str, db_conn) -> dict:
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            UPDATE Student
            SET preferred_voice = %s
            WHERE sid = %s OR CAST(user_id AS TEXT) = %s;
            """,
            (preferred_voice, str(student_id), str(student_id)),
        )
        db_conn.commit()
        return {
            "status": "success",
            "student_id": student_id,
            "preferred_voice": preferred_voice,
            "message": "Voice preference updated successfully.",
        }
    except Exception as exc:
        try:
            db_conn.rollback()
        except Exception:
            pass
        err_msg = str(exc)
        if "preferred_voice" in err_msg and "does not exist" in err_msg:
            raise RuntimeError(
                "Column 'preferred_voice' not found in table 'Student'. "
                "Please run: ALTER TABLE Student ADD COLUMN preferred_voice VARCHAR(100) DEFAULT 'Lekha';"
            ) from exc
        raise
    finally:
        cur.close()


def get_student_voice_preference(student_id: str, db_conn, default="Lekha") -> Optional[str]:
    """The settings API defaults to Lekha. Chat uses None for language-based selection."""
    try:
        with closing(db_conn.cursor()) as cur:
            cur.execute(
                """
                SELECT preferred_voice
                FROM Student
                WHERE sid = %s OR CAST(user_id AS TEXT) = %s;
                """,
                (str(student_id), str(student_id)),
            )
            row = cur.fetchone()
        return (row.get("preferred_voice") if row else None) or default
    except Exception:
        safe_rollback(db_conn)
        return default
