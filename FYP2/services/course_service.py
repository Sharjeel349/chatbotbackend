"""Course names, session references, prerequisites and future course choices."""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from FYP2.core.database import row_value, safe_rollback

logger = logging.getLogger(__name__)


def extract_course_mention(text: str, db_conn) -> Optional[dict[str, str]]:
    """Extract course code or title mentioned in the user query."""
    if not text or not db_conn:
        return None

    code_match = re.search(r"\b([A-Za-z]{2,4})[\s-]*(\d{3})\b", text)
    candidate_code = None
    if code_match:
        candidate_code = f"{code_match.group(1).upper()}-{code_match.group(2)}"

    abbr_map = {
        "oop": "CSC-102",
        "pf": "CSC-101",
        "dsa": "CSC-201",
        "data structures": "CSC-201",
        "data structure": "CSC-201",
        "web tech": "CSC-251",
        "web technology": "CSC-251",
        "web technologies": "CSC-251",
        "automata": "CSC-302",
        "theory of automata": "CSC-302",
        "dbms": "CSC-303",
        "database": "CSC-303",
        "databases": "CSC-303",
        "nlp": "CAI-364",
        "natural language processing": "CAI-364",
        "ml": "CAI-262",
        "machine learning": "CAI-262",
        "ai": "CAI-261",
        "programming for ai": "CAI-261",
        "os": "CSC-301",
        "operating systems": "CSC-301",
        "operating system": "CSC-301",
        "computer vision": "CAI-363",
        "computing vision": "CAI-363",
        "cv": "CAI-363",
        "map": "CSC-353",
        "mad": "CSC-353",
        "mobile application development": "CSC-353",
        "mobile application": "CSC-353",
        "mobile app development": "CSC-353",
        "mobile app": "CSC-353",
        "pdc": "CSC-314",
        "parallel and distributed computing": "CSC-314",
        "parallel computing": "CSC-314",
        "distributed computing": "CSC-314",
        "parallel & distributed computing": "CSC-314",
        "deep learning": "CAI-361",
        "ann": "CAI-361",
        "ict": "CSC-100",
        "software engineering": "CSC-205",
        "cc": "CSC-312",
        "compiler": "CSC-312",
        "compiler construction": "CSC-312",
        "dld": "CSC-111",
        "digital logic design": "CSC-111",
        "coal": "CSC-211",
        "algo": "CSC-401",
        "algorithms": "CSC-401",
        "analysis of algorithms": "CSC-401",
        "daa": "CSC-401",
        "web eng": "CSC-351",
        "web engineering": "CSC-351",
        "cyber security": "CSC-354",
        "fyp-1": "CSC-498",
        "fyp 1": "CSC-498",
        "fyp-i": "CSC-498",
        "fyp i": "CSC-498",
        "fyp-2": "CSC-499",
        "fyp 2": "CSC-499",
        "fyp-ii": "CSC-499",
        "fyp ii": "CSC-499",
        "fyp": "CSC-499",
        "calculus": "MTH-101",
        "linear algebra": "MTH-103",
        "technical writing": "ENG-401",
    }
    # Short abbreviations that collide with common Roman Urdu words (e.g. "se") must match uppercase only
    upper_abbr_map = {
        "SE": "CSC-205",
        "LA": "MTH-103",
    }
    text_lower = text.lower()

    def _lookup_course(cur_obj, cid: str) -> Optional[dict[str, str]]:
        cur_obj.execute("SELECT course_id, title FROM Course WHERE UPPER(course_id) = %s LIMIT 1;", (cid.upper(),))
        row = cur_obj.fetchone()
        if row:
            return {"course_id": row_value(row, "course_id", 0), "title": row_value(row, "title", 1)}
        return None

    cur = db_conn.cursor()
    try:
        if candidate_code:
            matched = _lookup_course(cur, candidate_code)
            if matched:
                return matched

        for upper_abbr, cid in upper_abbr_map.items():
            if re.search(r"\b" + re.escape(upper_abbr) + r"\b", text):
                matched = _lookup_course(cur, cid)
                if matched:
                    return matched

        for abbr, cid in abbr_map.items():
            if re.search(r"\b" + re.escape(abbr) + r"\b", text_lower):
                matched = _lookup_course(cur, cid)
                if matched:
                    return matched

        cur.execute("SELECT DISTINCT course_id, title FROM Course;")
        for row in cur.fetchall():
            c_id = row_value(row, "course_id", 0)
            c_title = row_value(row, "title", 1) or ""
            if len(c_title) > 4 and c_title.lower() in text_lower:
                return {"course_id": c_id, "title": c_title}
    except Exception:
        pass
    finally:
        cur.close()

    return None


def should_inherit_session_course(text: str) -> bool:
    """Return True if a short/anaphoric follow-up message may inherit the recent course topic."""
    if not text:
        return False
    lowered = text.lower().strip()
    stop_phrases = (
        "cgpa",
        "gpa",
        "freeze",
        "drop",
        "advisor",
        "details",
        "hi",
        "hello",
        "salam",
        "any of my",
        "mera koi",
        "konsa teacher",
        "which teacher",
        "strict",
        "all courses",
        "sari details",
    )
    return not any(p in lowered for p in stop_phrases)


def resolve_message_course_id(session_id: int, text: str, db_conn) -> Optional[str]:
    """Detect the course_id mentioned in a message, or fall back to a recent course in the same session."""
    if not text or not db_conn:
        return None

    course_info = extract_course_mention(text, db_conn)
    if course_info and course_info.get("course_id"):
        return course_info["course_id"]

    if not should_inherit_session_course(text):
        return None

    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT course_id
            FROM Chat_Message
            WHERE session_id = %s
              AND sender = 'User'
              AND course_id IS NOT NULL
              AND timestamp >= NOW() - INTERVAL '15 minutes'
            ORDER BY message_id DESC
            LIMIT 1;
            """,
            (session_id,),
        )
        row = cur.fetchone()
        return row_value(row, "course_id", 0) if row else None
    except Exception:
        return None
    finally:
        cur.close()


def get_course_prerequisites(db_conn):
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT c.course_id, c.title AS course_title,
                   p.course_id AS prerequisite_id, p.title AS prerequisite_title,
                   cp.sos, cp.discipline
            FROM Course_Prerequisite cp
            JOIN Course c ON cp.course_id = c.course_id AND cp.sos = c.sos
            JOIN Course p ON cp.prerequisite_id = p.course_id AND cp.sos = p.sos
            ORDER BY cp.sos ASC, c.title ASC;
            """
        )
        return cur.fetchall()
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch course prerequisites")
        return []
    finally:
        cur.close()


def get_course_prerequisite_details(course_id: str, student_id: str, db_conn) -> dict[str, Any]:
    """Fetches prerequisite courses for a given course and checks the student's passing status."""
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT course_id, title, credit_hours
            FROM Course
            WHERE course_id = %s
            LIMIT 1;
            """,
            (course_id,),
        )
        c_row = cur.fetchone()
        if not c_row:
            return {"course_id": course_id, "title": course_id, "prerequisites": []}

        course_title = row_value(c_row, "title", 1)

        # Get prerequisites
        cur.execute(
            """
            SELECT DISTINCT cp.prerequisite_id, p.title AS prereq_title
            FROM course_prerequisite cp
            JOIN Course p ON cp.prerequisite_id = p.course_id AND cp.sos = p.sos
            WHERE cp.course_id = %s;
            """,
            (course_id,),
        )
        prereq_rows = cur.fetchall() or []

        if not prereq_rows:
            cur.execute(
                """
                SELECT DISTINCT cp.prerequisite_id, p.title AS prereq_title
                FROM course_prerequisite cp
                JOIN Course c ON cp.course_id = c.course_id AND cp.sos = c.sos
                JOIN Course p ON cp.prerequisite_id = p.course_id AND cp.sos = p.sos
                WHERE UPPER(c.title) = UPPER(%s);
                """,
                (course_title,),
            )
            prereq_rows = cur.fetchall() or []

        prereqs = []
        for pr in prereq_rows:
            pid = row_value(pr, "prerequisite_id", 0)
            ptitle = row_value(pr, "prereq_title", 1)

            student_status = "Not Taken"
            grade = None
            if student_id:
                cur.execute(
                    """
                    SELECT e.grade
                    FROM Enrolment e
                    JOIN Course_Offering co ON e.offering_id = co.offering_id
                    WHERE e.student_id = %s AND (co.course_id = %s OR co.course_id ILIKE %s) AND e.grade IS NOT NULL
                    ORDER BY co.session DESC LIMIT 1;
                    """,
                    (student_id, pid, f"%{pid.split('-')[-1]}%"),
                )
                g_row = cur.fetchone()
                if g_row:
                    grade = row_value(g_row, "grade", 0)
                    if grade and grade != "F":
                        student_status = "Passed"
                    elif grade == "F":
                        student_status = "Failed"

            prereqs.append({
                "prerequisite_id": pid,
                "prerequisite_title": ptitle,
                "status": student_status,
                "grade": grade,
            })

        return {
            "course_id": course_id,
            "title": course_title,
            "prerequisites": prereqs,
        }
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch course prerequisite details")
        return {"course_id": course_id, "title": course_id, "prerequisites": []}
    finally:
        cur.close()


def check_student_prerequisite_status(student_id: str, db_conn):
    """Checks prerequisites specifically for the student's Scheme of Study and flags pass/fail/eligible status."""
    cur = db_conn.cursor()
    try:
        cur.execute("SELECT sos FROM Student WHERE sid = %s;", (student_id,))
        srow = cur.fetchone()
        sos = row_value(srow, "sos", 0)

        cur.execute(
            """
            SELECT
                target_c.course_id AS target_course_id,
                target_c.title AS target_course_title,
                prereq_c.course_id AS prereq_course_id,
                prereq_c.title AS prereq_course_title,
                cp.sos,
                cp.discipline,
                COALESCE((
                    SELECT e.grade
                    FROM Enrolment e
                    JOIN Course_Offering co ON e.offering_id = co.offering_id
                    WHERE co.course_id = prereq_c.course_id AND e.student_id = %s
                    ORDER BY CASE WHEN e.grade <> 'F' THEN 1 ELSE 2 END, e.enrolment_id DESC
                    LIMIT 1
                ), 'Not Taken') AS student_prereq_grade,
                CASE
                    WHEN EXISTS (
                        SELECT 1
                        FROM Enrolment e
                        JOIN Course_Offering co ON e.offering_id = co.offering_id
                        WHERE co.course_id = prereq_c.course_id
                          AND e.student_id = %s
                          AND e.grade IS NOT NULL
                          AND e.grade <> 'F'
                    ) THEN 'Eligible'
                    ELSE 'Not Eligible'
                END AS eligibility_status
            FROM Course_Prerequisite cp
            JOIN Course target_c ON cp.course_id = target_c.course_id AND cp.sos = target_c.sos
            JOIN Course prereq_c ON cp.prerequisite_id = prereq_c.course_id AND cp.sos = prereq_c.sos
            WHERE (%s IS NULL OR cp.sos = %s)
            ORDER BY target_c.title ASC;
            """,
            (student_id, student_id, sos, sos),
        )
        return cur.fetchall()
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not check student prerequisite status")
        return []
    finally:
        cur.close()


def get_next_semester_course_recommendations(student_id: str, db_conn) -> dict[str, Any]:
    """Recommends next semester subjects based on student's Scheme of Study, passed courses, and prerequisites."""
    cur = db_conn.cursor()
    try:
        # 1. Fetch student SOS, semester, and discipline
        cur.execute(
            """
            SELECT s.sid, s.sos, cs.semester, cs.discipline
            FROM Student s
            JOIN Class_Section cs ON s.section_id = cs.section_id
            WHERE s.sid = %s;
            """,
            (student_id,),
        )
        st_row = cur.fetchone()
        if not st_row:
            return {}
        sos = row_value(st_row, "sos", 1)
        current_semester = row_value(st_row, "semester", 2, "")
        discipline = row_value(st_row, "discipline", 3, "")

        if not sos:
            return {"error": "Student Scheme of Study (SOS) not assigned."}

        # 2. Passed courses
        cur.execute(
            """
            SELECT DISTINCT co.course_id
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            WHERE e.student_id = %s AND e.grade IS NOT NULL AND e.grade <> 'F';
            """,
            (student_id,),
        )
        passed_courses = set(row_value(r, "course_id", 0) for r in cur.fetchall())

        # 3. Currently registered courses (ongoing semester)
        cur.execute(
            """
            SELECT DISTINCT co.course_id
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            WHERE e.student_id = %s AND e.grade IS NULL;
            """,
            (student_id,),
        )
        currently_enrolled = set(row_value(r, "course_id", 0) for r in cur.fetchall())

        # 4. Failed courses not yet cleared
        cur.execute(
            """
            SELECT DISTINCT co.course_id, c.title
            FROM Enrolment e
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            WHERE e.student_id = %s AND e.grade = 'F'
              AND co.course_id NOT IN (
                  SELECT co2.course_id
                  FROM Enrolment e2
                  JOIN Course_Offering co2 ON e2.offering_id = co2.offering_id
                  WHERE e2.student_id = %s AND e2.grade IS NOT NULL AND e2.grade <> 'F'
              );
            """,
            (student_id, student_id),
        )
        unresolved_fails = [
            {"course_id": row_value(r, "course_id", 0),
             "title": row_value(r, "title", 1)}
            for r in cur.fetchall()
        ]

        # 5. All courses prescribed in student's SOS
        cur.execute(
            """
            SELECT course_id, title, credit_hours, course_type, skill_category
            FROM Course
            WHERE sos = %s
            ORDER BY course_id ASC;
            """,
            (sos,),
        )
        sos_courses = cur.fetchall()

        # 6. Prerequisites mapped for student's SOS
        cur.execute(
            """
            SELECT course_id, prerequisite_id
            FROM Course_Prerequisite
            WHERE sos = %s;
            """,
            (sos,),
        )
        prereq_map: dict[str, list[str]] = {}
        for r in cur.fetchall():
            cid = row_value(r, "course_id", 0)
            pid = row_value(r, "prerequisite_id", 1)
            prereq_map.setdefault(cid, []).append(pid)

        # 7. Categorize remaining courses
        remaining_courses = [
            c for c in sos_courses
            if row_value(c, "course_id", 0) not in passed_courses
            and row_value(c, "course_id", 0) not in currently_enrolled
        ]

        eligible_next = []
        locked_courses = []

        for c in remaining_courses:
            cid = row_value(c, "course_id", 0)
            title = row_value(c, "title", 1)
            cr = int(row_value(c, "credit_hours", 2, 3))
            ctype = row_value(c, "course_type", 3, "REQUIRED")

            reqs = prereq_map.get(cid, [])
            missing_prereqs = [r for r in reqs if r not in passed_courses]

            if not missing_prereqs:
                eligible_next.append({
                    "course_id": cid,
                    "title": title,
                    "credit_hours": cr,
                    "course_type": ctype,
                })
            else:
                locked_courses.append({
                    "course_id": cid,
                    "title": title,
                    "missing_prerequisites": missing_prereqs,
                })

        return {
            "student_sos": sos,
            "current_semester": current_semester,
            "discipline": discipline,
            "total_passed_courses": len(passed_courses),
            "unresolved_failed_courses_to_repeat": unresolved_fails,
            "eligible_courses_to_study_next": eligible_next[:10],
            "locked_courses_needing_prerequisites": locked_courses[:10],
        }
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not compute next semester course recommendations")
        return {}
    finally:
        cur.close()
