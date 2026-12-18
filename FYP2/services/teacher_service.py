from __future__ import annotations

from datetime import datetime
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SEMESTER_MIN_CGPA = {
    1: 1.00,
    2: 1.00,
    3: 1.25,
    4: 1.50,
    5: 1.75,
    6: 2.00,
    7: 2.25,
    8: 2.50,
}


def _safe_rollback(db_conn):
    try:
        db_conn.rollback()
    except Exception:
        pass


def _get_semester_number(semester_str: str) -> int:
    """Extract integer semester number from strings like '6th', 'Semester 6', '6'."""
    import re
    m = re.search(r"\d+", str(semester_str))
    return int(m.group()) if m else 1


# ==========================================
# 1. TEACHER PROFILE & ADVISORY OVERVIEW
# ==========================================

def get_teacher_profile(teacher_id: int, db_conn) -> Optional[Dict[str, Any]]:
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT t.teacher_id, t.user_id, u.name, u.email, t.department, t.designation
            FROM Teacher t
            JOIN Users u ON t.user_id = u.user_id
            WHERE t.teacher_id = %s;
            """,
            (teacher_id,),
        )
        teacher = cur.fetchone()
        if not teacher:
            return None

        # Fetch sections this teacher advises
        cur.execute(
            """
            SELECT section_code, semester, discipline
            FROM Class_Section
            WHERE advisor_id = %s
            ORDER BY section_code ASC;
            """,
            (teacher_id,),
        )
        sections = cur.fetchall()
        section_list = [f"{s['section_code']} ({s['semester']})" for s in sections]
        teacher["advised_sections"] = section_list
        teacher["advisory_sections"] = section_list

        # Fetch total advisees count
        cur.execute(
            """
            SELECT COUNT(s.sid) AS total
            FROM Class_Section cs
            JOIN Student s ON cs.section_id = s.section_id
            WHERE cs.advisor_id = %s;
            """,
            (teacher_id,),
        )
        adv_cnt = cur.fetchone()
        teacher["total_advisees_count"] = adv_cnt["total"] if adv_cnt and adv_cnt.get("total") else 0
        return teacher
    finally:
        cur.close()


# ==========================================
# 2. ADVISEES LIST (ALL STUDENTS IN SECTIONS)
# ==========================================

def get_teacher_advisees(teacher_id: int, db_conn) -> List[Dict[str, Any]]:
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT 
                s.sid AS student_id,
                u.name,
                u.email,
                cs.section_code,
                cs.semester,
                s.cgpa,
                COALESCE((
                    SELECT COUNT(DISTINCT co_f.course_id) 
                    FROM Enrolment e_f 
                    JOIN Course_Offering co_f ON e_f.offering_id = co_f.offering_id
                    WHERE e_f.student_id = s.sid AND (e_f.grade = 'F' OR e_f.grade = 'W')
                      AND co_f.course_id NOT IN (
                          SELECT co_p.course_id
                          FROM Enrolment e_p
                          JOIN Course_Offering co_p ON e_p.offering_id = co_p.offering_id
                          WHERE e_p.student_id = s.sid
                            AND e_p.grade IS NOT NULL
                            AND e_p.grade NOT IN ('F', 'W', 'I')
                      )
                ), 0) AS failed_courses_count,
                COALESCE((
                    SELECT SUM(c.credit_hours)
                    FROM Enrolment e
                    JOIN Course_Offering co ON e.offering_id = co.offering_id
                    JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
                    WHERE e.student_id = s.sid AND e.grade IS NOT NULL AND e.grade <> 'F'
                ), 0) AS completed_credits
            FROM Class_Section cs
            JOIN Student s ON cs.section_id = s.section_id
            JOIN Users u ON s.user_id = u.user_id
            WHERE cs.advisor_id = %s
            ORDER BY s.cgpa ASC NULLS FIRST, u.name ASC;
            """,
            (teacher_id,),
        )
        rows = cur.fetchall()

        # Add computed academic status
        results = []
        for r in rows:
            sem_num = _get_semester_number(r.get("semester", "1"))
            min_cgpa = SEMESTER_MIN_CGPA.get(sem_num, 1.50)
            cgpa = float(r["cgpa"]) if r.get("cgpa") is not None else 0.0
            failed_cnt = r.get("failed_courses_count", 0) or 0

            if cgpa < min_cgpa:
                status = "Probation Risk"
                is_at_risk = True
                risk_reason = f"CGPA ({cgpa:.2f}) is below the required {min_cgpa:.2f} for Semester {sem_num}"
            elif failed_cnt >= 2:
                status = "Academic Warning"
                is_at_risk = True
                risk_reason = f"Failed {failed_cnt} course(s)"
            else:
                status = "Good Standing"
                is_at_risk = False
                risk_reason = None

            r["academic_status"] = status
            r["is_at_risk"] = is_at_risk
            r["risk_reason"] = risk_reason
            r["warning_count"] = failed_cnt
            r["cgpa"] = cgpa
            r["latest_emotion"] = r.get("latest_emotion") or "Neutral"
            results.append(r)

        return results
    finally:
        cur.close()


# ==========================================
# 3. AT-RISK STUDENTS RADAR
# ==========================================

def get_at_risk_students(teacher_id: int, db_conn) -> List[Dict[str, Any]]:
    advisees = get_teacher_advisees(teacher_id, db_conn)
    cur = db_conn.cursor()
    at_risk = []

    try:
        for student in advisees:
            sid = student["student_id"]
            sem_num = _get_semester_number(student["semester"])
            min_cgpa = SEMESTER_MIN_CGPA.get(sem_num, 1.50)
            cgpa = student["cgpa"]

            risk_factors = []
            if cgpa < min_cgpa:
                risk_factors.append(f"CGPA ({cgpa:.2f}) is below the required {min_cgpa:.2f} for Semester {sem_num}")

            if student["failed_courses_count"] > 0:
                risk_factors.append(f"Failed {student['failed_courses_count']} course(s)")

            # Fetch specific failed courses
            cur.execute(
                """
                SELECT DISTINCT c.title 
                FROM Enrolment e
                JOIN Course_Offering co ON e.offering_id = co.offering_id
                JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
                WHERE e.student_id = %s AND (e.grade = 'F' OR e.grade = 'W')
                  AND co.course_id NOT IN (
                      SELECT co2.course_id
                      FROM Enrolment e2
                      JOIN Course_Offering co2 ON e2.offering_id = co2.offering_id
                      WHERE e2.student_id = %s
                        AND e2.grade IS NOT NULL
                        AND e2.grade NOT IN ('F', 'W', 'I')
                  );
                """,
                (sid, sid),
            )
            failed_titles = [row["title"] for row in cur.fetchall()]

            if risk_factors:
                recommended_action = (
                    "Schedule mandatory 1-on-1 counseling and repeat failed prerequisite courses."
                    if student["failed_courses_count"] >= 2
                    else "Recommend academic coaching and workload balance."
                )

                at_risk.append({
                    "student_id": sid,
                    "name": student["name"],
                    "section_code": student["section_code"],
                    "semester": student["semester"],
                    "cgpa": cgpa,
                    "min_required_cgpa": min_cgpa,
                    "risk_factors": risk_factors,
                    "failed_courses": failed_titles,
                    "recommended_action": recommended_action,
                })

        return at_risk
    finally:
        cur.close()


# ==========================================
# 4. EEG & COGNITIVE STATE WELLBEING
# ==========================================

def _normalize_cognitive_state(state_raw: Optional[str]) -> str:
    s = str(state_raw or "").strip().upper()
    if not s:
        return "Neutral"
    if "CALM" in s:
        return "Calm"
    if "FOCUS" in s or "ATTENT" in s:
        return "Focused"
    if "MILD" in s and "STRESS" in s:
        return "Mild Stress"
    if "MODERATE" in s and "STRESS" in s:
        return "Moderate Stress"
    if "SEVERE" in s and "STRESS" in s:
        return "Severe Stress"
    if "STRESS" in s:
        return "Stressed"
    return "Neutral"


_STATE_INTENSITY_MAP = {
    "Calm": 60,
    "Focused": 85,
    "Neutral": 50,
    "Mild Stress": 70,
    "Moderate Stress": 80,
    "Severe Stress": 95,
    "Stressed": 85,
}


def get_eeg_cognitive_analytics(teacher_id: int, db_conn) -> Dict[str, Any]:
    cur = db_conn.cursor()
    try:
        # 1. Real EEG_State counts scoped to this advisor's class students
        cur.execute(
            """
            SELECT es.mind_state AS state, COUNT(*) as count
            FROM EEG_State es
            JOIN chat_session sess ON es.session_id = sess.session_id
            JOIN student s ON sess.student_id = s.sid
            JOIN class_section sec ON s.section_id = sec.section_id
            WHERE sec.advisor_id = %s
              AND es.mind_state IS NOT NULL
            GROUP BY es.mind_state;
            """,
            (teacher_id,),
        )
        counts = cur.fetchall()

        # 2. Real chat_message emotion counts scoped to this advisor's class students
        cur.execute(
            """
            SELECT cm.emotion AS state, COUNT(*) as count
            FROM chat_message cm
            JOIN chat_session sess ON cm.session_id = sess.session_id
            JOIN student s ON sess.student_id = s.sid
            JOIN class_section sec ON s.section_id = sec.section_id
            WHERE sec.advisor_id = %s
              AND cm.sender = 'User'
              AND cm.emotion IS NOT NULL AND cm.emotion <> ''
            GROUP BY cm.emotion;
            """,
            (teacher_id,),
        )
        msg_counts = cur.fetchall()

        raw_map = {}
        for c in counts:
            st = str(c["state"]).strip().upper()
            raw_map[st] = raw_map.get(st, 0) + c["count"]
        for mc in msg_counts:
            st = str(mc["state"]).strip().upper()
            raw_map[st] = raw_map.get(st, 0) + mc["count"]

        calm_cnt = raw_map.get("CALM", 0)
        focused_cnt = raw_map.get("FOCUSED", 0) + raw_map.get("ATTENTIVE", 0)
        neutral_cnt = raw_map.get("NEUTRAL", 0)
        mild_stress_cnt = raw_map.get("MILD STRESS", 0)
        mod_stress_cnt = raw_map.get("MODERATE STRESS", 0)
        severe_stress_cnt = raw_map.get("SEVERE STRESS", 0) + raw_map.get("STRESSED", 0)
        stressed_cnt = mild_stress_cnt + mod_stress_cnt + severe_stress_cnt

        total_normalized = (
            calm_cnt + focused_cnt + neutral_cnt + mild_stress_cnt + mod_stress_cnt + severe_stress_cnt
        ) or 1
        percentages = {
            "Calm": round((calm_cnt / total_normalized) * 100, 1),
            "Focused": round((focused_cnt / total_normalized) * 100, 1),
            "Neutral": round((neutral_cnt / total_normalized) * 100, 1),
            "Mild Stress": round((mild_stress_cnt / total_normalized) * 100, 1),
            "Moderate Stress": round((mod_stress_cnt / total_normalized) * 100, 1),
            "Severe Stress": round((severe_stress_cnt / total_normalized) * 100, 1),
            "Stressed": round((stressed_cnt / total_normalized) * 100, 1),
        }
        dominant_candidates = {k: v for k, v in percentages.items() if k != "Stressed"}
        dominant_state = max(
            dominant_candidates,
            key=lambda k: dominant_candidates[k],
        ) if dominant_candidates else "Neutral"

        # 3. Fetch latest cognitive telemetry state ONCE per advisee student across the advisor's class
        cur.execute(
            """
            SELECT student_name, student_sid, course, timestamp, state
            FROM (
                SELECT DISTINCT ON (student_sid)
                       student_name, student_sid, course, timestamp, state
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
                ) all_events
                ORDER BY student_sid, timestamp DESC NULLS LAST
            ) latest_per_student
            ORDER BY timestamp DESC NULLS LAST
            LIMIT 50;
            """,
            (teacher_id, teacher_id),
        )
        msg_rows = cur.fetchall()

        recent_records = []
        for r in msg_rows:
            st_clean = _normalize_cognitive_state(r.get("state"))
            intensity = _STATE_INTENSITY_MAP.get(st_clean, 65)
            
            diff = datetime.now() - r["timestamp"] if r.get("timestamp") else None
            if diff:
                if diff.days == 0:
                    mins = int(diff.seconds / 60)
                    time_ago = f"{mins} mins ago" if mins < 60 else f"{int(mins/60)} hrs ago"
                elif diff.days == 1:
                    time_ago = "Yesterday"
                else:
                    time_ago = f"{diff.days} days ago"
            else:
                time_ago = "Recently"

            recent_records.append({
                "student_name": r["student_name"],
                "student_sid": r["student_sid"],
                "course": r["course"],
                "time_ago": time_ago,
                "state": st_clean,
                "intensity": intensity
            })

        insights = []
        if stressed_cnt > 0:
            insights.append(f"{stressed_cnt} recent sessions flagged with elevated stress/anxiety markers in academic chat & EEG telemetry.")
        if focused_cnt > 0:
            insights.append(f"{focused_cnt} learning sessions recorded in high focus state.")
        if calm_cnt > 0:
            insights.append(f"{calm_cnt} learning sessions recorded in relaxed, receptive calm state.")
        if not insights:
            insights.append("Student cognitive engagement is currently stable and balanced across cohorts.")

        return {
            "total_evaluations": total_normalized,
            "dominant_state": dominant_state,
            "mind_state_percentages": percentages,
            "recent_eeg_records": recent_records,
            "insights": insights,
        }
    except Exception as exc:
        logger.exception("Error calculating EEG cognitive analytics: %s", exc)
        _safe_rollback(db_conn)
        return {
            "total_evaluations": 0,
            "dominant_state": "Neutral",
            "mind_state_percentages": {"Neutral": 100.0},
            "recent_eeg_records": [],
            "insights": ["Cognitive telemetry is awaiting sensor feed."],
        }
    finally:
        cur.close()


# ==========================================
# 5. COURSES ENROLLED BY ADVISOR'S CLASS STUDENTS
# ==========================================

def get_teacher_courses(teacher_id: int, db_conn) -> List[Dict[str, Any]]:
    """Return courses taken by students in the class sections advised by this advisor."""
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT 
                MIN(co.offering_id) AS offering_id,
                UPPER(c.course_id) AS course_id,
                MAX(c.title) AS course_title,
                MAX(c.credit_hours) AS credit_hours,
                MAX(co.session) AS session,
                cs.section_code,
                COUNT(DISTINCT e.student_id) AS enrolled_count
            FROM Class_Section cs
            JOIN Student s ON cs.section_id = s.section_id
            JOIN Enrolment e ON e.student_id = s.sid
            JOIN Course_Offering co ON e.offering_id = co.offering_id
            JOIN Course c ON co.course_id = c.course_id AND co.sos = c.sos
            WHERE cs.advisor_id = %s
            GROUP BY UPPER(c.course_id), cs.section_code
            ORDER BY MAX(co.session) DESC, MAX(c.title) ASC;
            """,
            (teacher_id,),
        )
        offerings = cur.fetchall()

        # Subject-level stress counts strictly among this advisor's class students
        course_ids = list({off["course_id"] for off in offerings if off.get("course_id")})
        stress_count_map: Dict[str, int] = {}
        if course_ids:
            cur.execute(
                """
                SELECT UPPER(cm.course_id) AS course_id,
                       COUNT(DISTINCT s.sid) AS stressed_students_count
                FROM Chat_Message cm
                JOIN Chat_Session sess ON cm.session_id = sess.session_id
                JOIN Student s ON sess.student_id = s.sid
                JOIN Class_Section cs ON s.section_id = cs.section_id
                WHERE cs.advisor_id = %s
                  AND cm.sender = 'User'
                  AND UPPER(cm.course_id) = ANY(%s)
                  AND cm.emotion IS NOT NULL
                  AND UPPER(cm.emotion) LIKE '%%STRESS%%'
                GROUP BY UPPER(cm.course_id);
                """,
                (teacher_id, course_ids),
            )
            for s_row in cur.fetchall():
                stress_count_map[s_row["course_id"]] = int(s_row["stressed_students_count"] or 0)

        # Batch grade distribution strictly for this advisor's class students
        grade_dist_map: Dict[tuple, Dict[str, int]] = {}
        if offerings:
            cur.execute(
                """
                SELECT UPPER(co.course_id) AS course_id,
                       cs.section_code,
                       e.grade,
                       COUNT(*) AS count
                FROM Class_Section cs
                JOIN Student s ON cs.section_id = s.section_id
                JOIN Enrolment e ON e.student_id = s.sid
                JOIN Course_Offering co ON e.offering_id = co.offering_id
                WHERE cs.advisor_id = %s
                  AND e.grade IS NOT NULL
                GROUP BY UPPER(co.course_id), cs.section_code, e.grade;
                """,
                (teacher_id,),
            )
            for g_row in cur.fetchall():
                key = (g_row["course_id"], g_row["section_code"])
                grade_dist_map.setdefault(key, {})[g_row["grade"]] = int(g_row["count"] or 0)

        for off in offerings:
            key = (off["course_id"], off["section_code"])
            off["grade_distribution"] = grade_dist_map.get(key, {})
            off["stressed_students_count"] = stress_count_map.get(off["course_id"], 0)

        return offerings
    finally:
        cur.close()


# ==========================================
# 5B. SUBJECT-WISE STUDENT STRESS ANALYTICS
# ==========================================

def get_subject_wise_stress(
    teacher_id: int,
    course_id: Optional[str] = None,
    scope: str = "advisees",
    db_conn=None,
) -> List[Dict[str, Any]]:
    """
    Aggregate stressed students grouped by subject/course from Chat_Message.course_id.

    Defaults to scope='advisees' (students in the advisor's assigned Class_Section).
    Also supports scope='taught' or scope='all'.
    """
    if not db_conn:
        return []

    resolved_course_id: Optional[str] = None
    course_query = (course_id or "").strip()
    if course_query:
        from FYP2.services.voice_service import extract_course_mention

        mention = extract_course_mention(course_query, db_conn)
        resolved_course_id = mention["course_id"] if mention else course_query.upper()

    cur = db_conn.cursor()
    try:
        where_clauses = [
            "cm.sender = 'User'",
            "cm.course_id IS NOT NULL",
            "cm.emotion IS NOT NULL",
            "UPPER(cm.emotion) LIKE '%%STRESS%%'",
        ]
        params: List[Any] = []

        if resolved_course_id:
            where_clauses.append("UPPER(cm.course_id) = %s")
            params.append(resolved_course_id.upper())

        scope_norm = (scope or "all").strip().lower()
        if scope_norm == "advisees":
            where_clauses.append("cs.advisor_id = %s")
            params.append(teacher_id)
        elif scope_norm == "taught":
            where_clauses.append(
                """
                EXISTS (
                    SELECT 1 FROM Course_Offering co_t
                    WHERE co_t.teacher_id = %s
                      AND UPPER(co_t.course_id) = UPPER(cm.course_id)
                )
                """
            )
            params.append(teacher_id)

        where_sql = " AND ".join(where_clauses)
        cur.execute(
            f"""
            SELECT
                UPPER(cm.course_id) AS course_id,
                COALESCE(c_meta.title, UPPER(cm.course_id)) AS course_title,
                s.sid AS student_id,
                u.name AS student_name,
                s.cgpa,
                COALESCE(cs.semester, 'N/A') AS semester,
                COALESCE(cs.section_code, 'N/A') AS section_code,
                COUNT(*) AS stress_messages_count,
                MAX(cm.timestamp) AS latest_stress_at,
                (ARRAY_AGG(cm.emotion ORDER BY cm.timestamp DESC NULLS LAST, cm.message_id DESC))[1] AS latest_emotion
            FROM Chat_Message cm
            JOIN Chat_Session sess ON cm.session_id = sess.session_id
            JOIN Student s ON sess.student_id = s.sid
            JOIN Users u ON s.user_id = u.user_id
            LEFT JOIN Class_Section cs ON s.section_id = cs.section_id
            LEFT JOIN (
                SELECT UPPER(course_id) AS course_id, MAX(title) AS title
                FROM Course
                GROUP BY UPPER(course_id)
            ) c_meta ON c_meta.course_id = UPPER(cm.course_id)
            WHERE {where_sql}
            GROUP BY
                UPPER(cm.course_id),
                c_meta.title,
                s.sid,
                u.name,
                s.cgpa,
                cs.semester,
                cs.section_code
            ORDER BY latest_stress_at DESC NULLS LAST, stress_messages_count DESC;
            """,
            tuple(params),
        )
        rows = cur.fetchall() or []

        subjects: Dict[str, Dict[str, Any]] = {}
        for r in rows:
            cid = r["course_id"]
            subject = subjects.get(cid)
            if not subject:
                subject = {
                    "course_id": cid,
                    "course_title": r["course_title"],
                    "stressed_students_count": 0,
                    "stress_messages_count": 0,
                    "latest_stress_at": r["latest_stress_at"],
                    "students": [],
                }
                subjects[cid] = subject

            msg_count = int(r["stress_messages_count"] or 0)
            ts = r["latest_stress_at"]
            subject["stressed_students_count"] += 1
            subject["stress_messages_count"] += msg_count
            if ts and (subject["latest_stress_at"] is None or ts > subject["latest_stress_at"]):
                subject["latest_stress_at"] = ts

            subject["students"].append(
                {
                    "student_id": r["student_id"],
                    "name": r["student_name"],
                    "cgpa": float(r["cgpa"]) if r.get("cgpa") is not None else None,
                    "semester": str(r["semester"]),
                    "section_code": str(r["section_code"]),
                    "latest_emotion": _normalize_cognitive_state(r.get("latest_emotion")),
                    "stress_messages_count": msg_count,
                    "latest_stress_at": ts,
                }
            )

        result = list(subjects.values())
        result.sort(
            key=lambda item: (item["stressed_students_count"], item["stress_messages_count"]),
            reverse=True,
        )
        return result
    except Exception:
        _safe_rollback(db_conn)
        logger.exception("Could not fetch subject-wise student stress")
        return []
    finally:
        cur.close()


# ==========================================
# 6. STUDENT 360° BRIEF FOR ADVISOR
# ==========================================

def get_student_academic_brief(student_id: str, db_conn) -> Optional[Dict[str, Any]]:
    from FYP2.services.voice_service import (
        get_current_enrollments,
        get_failed_courses,
        get_student_profile,
        get_completed_credit_hours,
        check_student_prerequisite_status,
    )

    profile = get_student_profile(student_id, db_conn)
    if not profile:
        return None

    current_courses = get_current_enrollments(student_id, db_conn)
    failed = get_failed_courses(student_id, db_conn)
    credits_info = get_completed_credit_hours(student_id, db_conn)
    prereqs = check_student_prerequisite_status(student_id, db_conn)

    # Ineligible prerequisites
    blocked = [p for p in prereqs if p.get("eligibility_status") == "Not Eligible"]

    # Generate heuristic executive summary
    cgpa_val = float(profile["cgpa"]) if profile.get("cgpa") is not None else 0.0
    failed_names = ", ".join([f["title"] for f in failed]) if failed else "None"
    
    summary = (
        f"Student {profile['name']} ({profile['registration_no']}) is in semester {profile['semester']} "
        f"with a CGPA of {cgpa_val:.2f}. Total completed credits: {credits_info.get('completed_credits', 0)}. "
        f"Failed courses to repeat: {failed_names}. Currently taking {len(current_courses)} courses."
    )

    return {
        "student_id": profile["registration_no"],
        "name": profile["name"],
        "cgpa": cgpa_val,
        "semester": profile["semester"],
        "section_code": profile["section_code"],
        "completed_credits": credits_info.get("completed_credits", 0),
        "current_enrolled_courses": current_courses,
        "failed_courses": failed,
        "prerequisite_blockers": blocked,
        "ai_advisor_summary": summary,
    }


# ==========================================
# 7. ADVISORY NOTES
# ==========================================

def ensure_notes_table_exists(db_conn):
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS Advisor_Note (
                note_id SERIAL PRIMARY KEY,
                teacher_id INT NOT NULL,
                student_id VARCHAR(20) NOT NULL,
                note_text TEXT NOT NULL,
                action_plan TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        db_conn.commit()
    except Exception:
        _safe_rollback(db_conn)
    finally:
        cur.close()


def save_advisory_note(teacher_id: int, student_id: str, note_text: str, action_plan: Optional[str], db_conn) -> Dict[str, Any]:
    ensure_notes_table_exists(db_conn)
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            INSERT INTO Advisor_Note (teacher_id, student_id, note_text, action_plan)
            VALUES (%s, %s, %s, %s)
            RETURNING note_id, teacher_id, student_id, note_text, action_plan, created_at;
            """,
            (teacher_id, student_id, note_text, action_plan),
        )
        note = cur.fetchone()
        db_conn.commit()

        # Automatically trigger an in-app notification for the student
        try:
            from FYP2.services import notification_service
            note_summary = note_text[:120] + "..." if len(note_text) > 120 else note_text
            msg = f"Your Academic Advisor logged a note: \"{note_summary}\""
            if action_plan:
                msg += f"\nAction Plan: {action_plan}"
            notification_service.create_notification(
                student_id=student_id,
                teacher_id=teacher_id,
                title="Advisor Logged Counseling Note",
                message=msg,
                notification_type="note",
                meeting_time=None,
                location=None,
                db_conn=db_conn,
            )
        except Exception as notif_err:
            logger.warning(f"Could not dispatch advising note notification: {notif_err}")

        return note
    finally:
        cur.close()


def get_advisory_notes(student_id: str, db_conn) -> List[Dict[str, Any]]:
    ensure_notes_table_exists(db_conn)
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT an.note_id, an.teacher_id, an.student_id, u.name AS teacher_name,
                   an.note_text, an.action_plan, an.created_at
            FROM Advisor_Note an
            JOIN Teacher t ON an.teacher_id = t.teacher_id
            JOIN Users u ON t.user_id = u.user_id
            WHERE an.student_id = %s
            ORDER BY an.created_at DESC;
            """,
            (student_id,),
        )
        return cur.fetchall()
    finally:
        cur.close()
