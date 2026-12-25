"""Read session emotions, EEG statistics and course stress reports."""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

from FYP2.core.database import safe_rollback
from FYP2.services.course_service import extract_course_mention

logger = logging.getLogger(__name__)


def get_latest_emotion(db_conn, session_id: int | None = None) -> str:
    cur = db_conn.cursor()
    try:
        def _extract_state(row):
            if not row:
                return None
            if isinstance(row, dict):
                return row.get("mind_state") or row.get("mind_State")
            if isinstance(row, (tuple, list)) and len(row) > 0:
                return row[0]
            return getattr(row, "mind_state", None)

        if session_id:
            cur.execute(
                "SELECT mind_state FROM eeg_state WHERE session_id = %s ORDER BY eeg_state_id DESC LIMIT 1",
                (session_id,)
            )
            state = _extract_state(cur.fetchone())
            if state:
                return state

            # Fallback to latest live data if the 30-second window has not completed yet
            cur.execute(
                "SELECT mind_state FROM eeg_live_data WHERE session_id = %s ORDER BY eeg_data_id DESC LIMIT 1",
                (session_id,)
            )
            state = _extract_state(cur.fetchone())
            if state:
                return state

        cur.execute(
            "SELECT mind_state FROM eeg_state ORDER BY eeg_state_id DESC LIMIT 1"
        )
        state = _extract_state(cur.fetchone())
        return state if state else "Neutral"
    except Exception:
        safe_rollback(db_conn)
        logger.exception("Could not fetch the latest EEG state")
        return "Neutral"
    finally:
        cur.close()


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
        safe_rollback(db_conn)
        return {
            "total_evaluations": 0,
            "dominant_state": "Neutral",
            "mind_state_percentages": {"Neutral": 100.0},
            "recent_eeg_records": [],
            "insights": ["Cognitive telemetry is awaiting sensor feed."],
        }
    finally:
        cur.close()


def get_overall_subject_stress(days: int, end_date: date | None, db_conn):
    """Only course totals leave the database, including students without an advisor."""
    end = end_date or date.today()
    start = end - timedelta(days=days - 1)
    with db_conn.cursor() as cur:
        cur.execute("""
            SELECT UPPER(cm.course_id) AS course_id,
                   COALESCE(c.title, UPPER(cm.course_id)) AS course_title,
                   COUNT(DISTINCT s.sid) AS stressed_students_count,
                   COUNT(*) AS stress_messages_count
            FROM Chat_Message cm
            JOIN Chat_Session sess ON sess.session_id = cm.session_id
            JOIN Student s ON s.sid = sess.student_id
            LEFT JOIN (
                SELECT UPPER(course_id) AS course_id, MAX(title) AS title
                FROM Course
                GROUP BY UPPER(course_id)
            ) c ON c.course_id = UPPER(cm.course_id)
            WHERE cm.sender = 'User' AND TRIM(cm.course_id) <> ''
              AND UPPER(cm.emotion) LIKE '%%STRESS%%'
              AND cm.timestamp >= %s AND cm.timestamp < %s
            GROUP BY UPPER(cm.course_id), c.title
            ORDER BY stressed_students_count DESC, stress_messages_count DESC, course_id
        """, (start, end + timedelta(days=1)))
        return cur.fetchall()


def get_subject_wise_stress(
    teacher_id: int,
    course_id: Optional[str] = None,
    scope: str = "advisees",
    db_conn=None,
) -> List[Dict[str, Any]]:
    """Individual details always stay within the advisor's assigned sections."""
    if not db_conn:
        return []

    resolved_course_id: Optional[str] = None
    course_query = (course_id or "").strip()
    if course_query:
        mention = extract_course_mention(course_query, db_conn)
        resolved_course_id = mention["course_id"] if mention else course_query.upper()

    cur = db_conn.cursor()
    try:
        where_clauses = [
            "cm.sender = 'User'",
            "TRIM(cm.course_id) <> ''",
            "cm.emotion IS NOT NULL",
            "UPPER(cm.emotion) LIKE '%%STRESS%%'",
            "cs.advisor_id = %s",
        ]
        params: List[Any] = [teacher_id]

        if resolved_course_id:
            where_clauses.append("UPPER(cm.course_id) = %s")
            params.append(resolved_course_id.upper())

        if scope == "taught":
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
            JOIN Class_Section cs ON s.section_id = cs.section_id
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
        safe_rollback(db_conn)
        logger.exception("Could not fetch subject-wise student stress")
        return []
    finally:
        cur.close()


def get_chat_usage(start_date: date, end_date: date, db_conn):
    with db_conn.cursor() as cur:
        cur.execute("""
            WITH student_usage AS (
                SELECT sess.student_id,
                       COALESCE(NULLIF(TRIM(cs.discipline), ''), 'Unknown') AS discipline,
                       COALESCE(NULLIF(TRIM(cs.semester), ''), 'Unknown') AS semester,
                       BOOL_OR(UPPER(cm.emotion) LIKE '%%STRESS%%') AS flagged
                FROM chat_message cm
                JOIN chat_session sess ON sess.session_id = cm.session_id
                JOIN student s ON s.sid = sess.student_id
                LEFT JOIN class_section cs ON cs.section_id = s.section_id
                WHERE cm.sender = 'User' AND cm.timestamp >= %s
                  AND cm.timestamp < (%s::date + 1)
                GROUP BY sess.student_id, cs.discipline, cs.semester
            )
            SELECT discipline, semester, COUNT(*) AS active_students,
                   COUNT(*) FILTER (WHERE flagged) AS flagged_students,
                   ROUND(100.0 * COUNT(*) FILTER (WHERE flagged) / COUNT(*), 2)
                       AS flagged_percentage
            FROM student_usage
            GROUP BY discipline, semester
            ORDER BY discipline, semester
        """, (start_date, end_date))
        return cur.fetchall()
