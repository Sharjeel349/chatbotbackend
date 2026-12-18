from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import time
import uuid
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Optional 

import pyttsx3
import requests
from pydub import AudioSegment

from FYP2.services.roman_urdu_service import (
    clean_and_normalize_roman_urdu,
    contains_urdu_script,
    transliterate_urdu_to_roman,
)
from FYP2.services.tts_voice_service import strip_markdown_for_tts
from FYP2.services.advisor_graph import AdvisorState, advisor_graph


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[1]
from dotenv import load_dotenv
load_dotenv(BASE_DIR / ".env")

AUDIO_DIR = BASE_DIR / "static" / "audio"
MODEL_CACHE_DIR = BASE_DIR / "model_cache"
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

import torch

DEVICE = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
COMPUTE_TYPE = os.getenv("COMPUTE_TYPE", "float16" if DEVICE == "cuda" else "int8")
WHISPER_MODEL = os.getenv(
    "WHISPER_MODEL",
    "large-v3-turbo" if torch.cuda.is_available() else "base",
)
STT_BACKEND = os.getenv("STT_BACKEND", "faster-whisper")
MAX_HISTORY_MESSAGES = 3

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")
OLLAMA_MODEL_DEFAULT = os.getenv("OLLAMA_MODEL", "qwen2.5:7b-instruct")
OLLAMA_MODEL_ENGLISH = os.getenv("OLLAMA_MODEL_ENGLISH", OLLAMA_MODEL_DEFAULT)
OLLAMA_MODEL_ROMAN_URDU = os.getenv("OLLAMA_MODEL_ROMAN_URDU", OLLAMA_MODEL_DEFAULT)


@lru_cache(maxsize=1)
def get_available_ollama_models() -> set[str]:
    try:
        res = requests.get("http://127.0.0.1:11434/api/tags", timeout=2)
        if res.status_code == 200:
            models = res.json().get("models", [])
            names = set()
            for m in models:
                n = m.get("name", "")
                names.add(n)
                names.add(n.split(":")[0])
            return names
    except Exception:
        pass
    return set()


def resolve_ollama_model(preferred: str, fallback: str = "qwen2.5:7b-instruct") -> str:
    available = get_available_ollama_models()
    if not available:
        return preferred
    if preferred in available or preferred.split(":")[0] in available:
        return preferred
    return fallback


_stt_lock = threading.Lock()

URDU_LANGUAGE_CODES = {"ur", "hi", "pa"}


def _event(event_type: str, **payload: Any) -> dict[str, Any]:
    return {"type": event_type, **payload}


def encode_stream_event(event: dict[str, Any]) -> bytes:
    return (json.dumps(event, ensure_ascii=False, default=str) + "\n").encode("utf-8")


ROMAN_URDU_KEYWORDS = {
    "mera", "meri", "mere", "mery", "apna", "apni", "apne", "aap", "ka", "ki", "ke",
    "ko", "se", "mein", "par", "hai", "hain", "ha", "he", "ho", "hu", "hoon", "tha", "thi",
    "the", "kya", "kia", "kaisa", "kaisi", "kaise", "kesa", "kese", "kitna", "kitni", "kitne",
    "kitnay", "batao", "bataen", "bataey", "batai", "btao", "bata", "mujhe", "sunao", "karna", "karne",
    "bhi", "nahi", "nahin", "sir", "madam", "pas", "pass", "fail", "kon", "sa", "konsa",
    "konsi", "koun", "kaun", "strict", "sari", "saray", "sare", "details", "karo", "dikhao",
    "parhai", "acha", "achi", "ache", "hoga", "hogi", "honge", "karein", "bohat", "zaroorat",
    "kuch", "kisi", "pareshan", "tension", "hosla", "subject", "subjects", "course", "courses",
    "shandar", "safe", "clear", "teacher", "teachers"
}

def is_hallucination(text: str) -> bool:
    """Check if Whisper hallucinated repetitive words (e.g. 'ayk ayk ayk...' or 'ایک ایک ایک...')."""
    words = text.strip().split()
    if len(words) >= 4:
        from collections import Counter

        top_word, count = Counter(w.casefold() for w in words).most_common(1)[0]
        if count / len(words) > 0.5:
            return True
        if re.search(r"\b(\w+)(?:\s+\1){3,}\b", text, re.IGNORECASE):
            return True
    return False


def response_language(language_code: str, transcript: str) -> str:
    if language_code.lower() in URDU_LANGUAGE_CODES or contains_urdu_script(transcript):
        return "roman_urdu"
    words = set(re.findall(r"[a-z]+", transcript.casefold()))
    if len(words & ROMAN_URDU_KEYWORDS) >= 1:
        return "roman_urdu"
    return "english"


@lru_cache(maxsize=1)
def get_stt_model():
    if STT_BACKEND == "faster-whisper":
        try:
            from faster_whisper import WhisperModel

            logger.info(
                "Loading faster-whisper model '%s' on device '%s' with '%s'",
                WHISPER_MODEL,
                DEVICE,
                COMPUTE_TYPE,
            )
            model = WhisperModel(
                WHISPER_MODEL,
                device=DEVICE,
                compute_type=COMPUTE_TYPE,
                cpu_threads=min(4, os.cpu_count() or 2) if DEVICE == "cpu" else 1,
                num_workers=1,
                download_root=str(MODEL_CACHE_DIR),
            )
            return "faster-whisper", model
        except Exception:
            logger.exception("faster-whisper failed; using OpenAI Whisper fallback")

    import whisper

    logger.info("Loading OpenAI Whisper model '%s'", WHISPER_MODEL)
    return "openai-whisper", whisper.load_model(WHISPER_MODEL)



def warm_up_models() -> None:
    """Load speech recognition during API startup instead of the first request."""
    get_stt_model()


def _transcribe(audio_path: Path) -> tuple[str, str]:
    with _stt_lock:
        backend, model = get_stt_model()
        initial_prompt = (
            "میرا سی جی پی اے کتنا ہے، رزلٹ، کورسز، فیس، سمسٹر، ایڈوائزر، امتحان، داخلہ، "
            "BIIT, Arid, CGPA, GPA, semester, course, prerequisite, drop, freeze, "
            "unfreeze, withdrawal, probation, cease, attendance, fee, challan, installment, exam, mid-term, final-term"
        )
        if backend == "faster-whisper":
            segments, info = model.transcribe(
                str(audio_path),
                beam_size=1,
                temperature=0,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                initial_prompt=initial_prompt,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            detected_lang = info.language or "en"
            if is_hallucination(text):
                logger.warning("Detected Whisper repetition hallucination in text: %s", text)
                text = ""
            return text, detected_lang

        result = model.transcribe(
            str(audio_path),
            fp16=False,
            temperature=0,
            beam_size=1,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
            verbose=False,
        )
        text = result.get("text", "").strip()
        detected_lang = result.get("language", "en")
        if is_hallucination(text):
            logger.warning("Detected Whisper repetition hallucination in text: %s", text)
            text = ""
        return text, detected_lang


def _safe_rollback(db_conn) -> None:
    try:
        db_conn.rollback()
    except Exception:
        logger.exception("Database rollback failed")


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
        _safe_rollback(db_conn)
        logger.exception("Could not fetch the latest EEG state")
        return "Neutral"
    finally:
        cur.close()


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


def get_transcript(student_id: str, db_conn):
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
            LIMIT 8;
            """,
            (student_id,),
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
        _safe_rollback(db_conn)
        logger.exception("Could not fetch course prerequisites")
        return []
    finally:
        cur.close()


def get_teacher_strictness_stats(db_conn, active_only: bool = True):
    cur = db_conn.cursor()
    try:
        if active_only:
            cur.execute(
                """
                WITH active_teachers AS (
                    SELECT DISTINCT co.teacher_id
                    FROM Course_Offering co
                    WHERE co.session IN (
                        SELECT DISTINCT session FROM Course_Offering ORDER BY session DESC LIMIT 2
                    )
                )
                SELECT u.name AS teacher_name,
                       COUNT(e.grade) AS total_graded,
                       COUNT(*) FILTER (WHERE e.grade = 'A') AS total_a,
                       COUNT(*) FILTER (WHERE e.grade = 'F') AS total_f,
                       ROUND(COALESCE(COUNT(*) FILTER (WHERE e.grade = 'F')::numeric / NULLIF(COUNT(e.grade), 0) * 100, 0), 1) AS f_rate,
                       ROUND(COALESCE(COUNT(*) FILTER (WHERE e.grade = 'A')::numeric / NULLIF(COUNT(e.grade), 0) * 100, 0), 1) AS a_rate
                FROM active_teachers at
                JOIN Teacher t ON at.teacher_id = t.teacher_id
                JOIN Users u ON t.user_id = u.user_id
                LEFT JOIN Course_Offering co_hist ON t.teacher_id = co_hist.teacher_id
                LEFT JOIN Enrolment e ON co_hist.offering_id = e.offering_id AND e.grade IS NOT NULL
                GROUP BY u.name
                HAVING COUNT(e.grade) >= 50
                ORDER BY f_rate DESC;
                """
            )
            rows = cur.fetchall()
            if rows:
                return rows

        cur.execute(
            """
            SELECT u.name AS teacher_name,
                   COUNT(e.grade) AS total_graded,
                   COUNT(*) FILTER (WHERE e.grade = 'A') AS total_a,
                   COUNT(*) FILTER (WHERE e.grade = 'F') AS total_f,
                   ROUND(COALESCE(COUNT(*) FILTER (WHERE e.grade = 'F')::numeric / NULLIF(COUNT(e.grade), 0) * 100, 0), 1) AS f_rate,
                   ROUND(COALESCE(COUNT(*) FILTER (WHERE e.grade = 'A')::numeric / NULLIF(COUNT(e.grade), 0) * 100, 0), 1) AS a_rate
            FROM Teacher t
            JOIN Users u ON t.user_id = u.user_id
            JOIN Course_Offering co ON t.teacher_id = co.teacher_id
            JOIN Enrolment e ON co.offering_id = e.offering_id
            WHERE e.grade IS NOT NULL
            GROUP BY u.name
            HAVING COUNT(e.grade) >= 50
            ORDER BY f_rate DESC
            LIMIT 30;
            """
        )
        return cur.fetchall()
    finally:
        cur.close()


def extract_course_mention(text: str, db_conn) -> Optional[dict[str, str]]:
    """Extract course code or title mentioned in the user query."""
    if not text or not db_conn:
        return None

    code_match = re.search(r"\b([A-Za-z]{3})[\s-]*(\d{3})\b", text)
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
            return {"course_id": _row_val(row, "course_id", 0), "title": _row_val(row, "title", 1)}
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
            c_id = _row_val(row, "course_id", 0)
            c_title = _row_val(row, "title", 1) or ""
            if len(c_title) > 4 and c_title.lower() in text_lower:
                return {"course_id": c_id, "title": c_title}
    except Exception:
        pass
    finally:
        cur.close()

    return None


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

        course_title = _row_val(c_row, "title", 1)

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
            pid = _row_val(pr, "prerequisite_id", 0)
            ptitle = _row_val(pr, "prereq_title", 1)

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
                    grade = _row_val(g_row, "grade", 0)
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
        _safe_rollback(db_conn)
        logger.exception("Could not fetch course prerequisite details")
        return {"course_id": course_id, "title": course_id, "prerequisites": []}
    finally:
        cur.close()


def get_course_teachers_strictness_stats(course_id_or_title: str, db_conn) -> list[dict[str, Any]]:
    """Retrieve all teachers teaching a specific course in recent sessions, ranked by strictness."""
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            WITH target_course AS (
                SELECT course_id, title 
                FROM Course 
                WHERE course_id ILIKE %s OR title ILIKE %s 
                LIMIT 1
            ),
            target_offerings AS (
                SELECT DISTINCT ON (co.offering_id)
                       co.offering_id,
                       co.course_id,
                       tc.title,
                       cs.section_code,
                       co.session,
                       t.teacher_id,
                       u.name AS teacher_name
                FROM Course_Offering co
                JOIN target_course tc ON co.course_id = tc.course_id
                JOIN Class_Section cs ON co.section_id = cs.section_id
                JOIN Teacher t ON co.teacher_id = t.teacher_id
                JOIN Users u ON t.user_id = u.user_id
                WHERE co.session IN (SELECT DISTINCT session FROM Course_Offering ORDER BY session DESC LIMIT 2)
            )
            SELECT ct.course_id,
                   ct.title,
                   ct.teacher_name,
                   array_agg(DISTINCT ct.section_code) AS sections,
                   COUNT(e.grade) AS total_graded,
                   COUNT(*) FILTER (WHERE e.grade = 'A') AS total_a,
                   COUNT(*) FILTER (WHERE e.grade = 'F') AS total_f,
                   ROUND(COALESCE(COUNT(*) FILTER (WHERE e.grade = 'F')::numeric / NULLIF(COUNT(e.grade), 0) * 100, 0), 1) AS f_rate,
                   ROUND(COALESCE(COUNT(*) FILTER (WHERE e.grade = 'A')::numeric / NULLIF(COUNT(e.grade), 0) * 100, 0), 1) AS a_rate
            FROM target_offerings ct
            LEFT JOIN Course_Offering co_hist ON ct.teacher_id = co_hist.teacher_id
            LEFT JOIN Enrolment e ON co_hist.offering_id = e.offering_id AND e.grade IS NOT NULL
            GROUP BY ct.course_id, ct.title, ct.teacher_name
            ORDER BY f_rate ASC, a_rate DESC;
            """,
            (f"%{course_id_or_title}%", f"%{course_id_or_title}%"),
        )
        results = []
        for r in cur.fetchall():
            results.append({
                "course_id": _row_val(r, "course_id", 0),
                "title": _row_val(r, "title", 1),
                "teacher_name": _row_val(r, "teacher_name", 2),
                "sections": _row_val(r, "sections", 3, []),
                "total_graded": int(_row_val(r, "total_graded", 4, 0)),
                "total_a": int(_row_val(r, "total_a", 5, 0)),
                "total_f": int(_row_val(r, "total_f", 6, 0)),
                "f_rate": float(_row_val(r, "f_rate", 7, 0.0)),
                "a_rate": float(_row_val(r, "a_rate", 8, 0.0)),
            })
        return results
    finally:
        cur.close()


def _row_val(row, key: str, idx: int = 0, default=None):
    if not row:
        return default
    if isinstance(row, dict):
        return row.get(key, default)
    try:
        return row[idx]
    except (IndexError, TypeError, KeyError):
        return default


def get_completed_credit_hours(student_id: str, db_conn):
    """Calculates total credit hours earned and degree completion progress based on the student's Scheme of Study."""
    cur = db_conn.cursor()
    try:
        cur.execute("SELECT sos FROM Student WHERE sid = %s;", (student_id,))
        sos_row = cur.fetchone()
        sos = _row_val(sos_row, "sos", 0)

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
        completed_credits = int(_row_val(row, "completed_credits", 0, 0))
        total_passed_courses = int(_row_val(row, "total_passed_courses", 1, 0))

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
                total_sos_courses = int(_row_val(sos_stats, "total_courses", 0, 44))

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
        _safe_rollback(db_conn)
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
        _safe_rollback(db_conn)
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
        _safe_rollback(db_conn)
        logger.exception("Could not fetch current teachers and courses")
        return []
    finally:
        cur.close()


def check_student_prerequisite_status(student_id: str, db_conn):
    """Checks prerequisites specifically for the student's Scheme of Study and flags pass/fail/eligible status."""
    cur = db_conn.cursor()
    try:
        cur.execute("SELECT sos FROM Student WHERE sid = %s;", (student_id,))
        srow = cur.fetchone()
        sos = _row_val(srow, "sos", 0)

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
        _safe_rollback(db_conn)
        logger.exception("Could not check student prerequisite status")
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
        _safe_rollback(db_conn)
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
        _safe_rollback(db_conn)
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
            attempt_num = int(_row_val(r, "highest_attempt", 2, 1))
            passed = bool(_row_val(r, "has_passed_course", 5, False))
            status = "Passed on Repeat" if passed else "Action Required: Currently Unresolved"
            urgency = "High Warning (3+ attempts)" if attempt_num >= 3 else "Repeat Warning (Attempt 2)"
            warnings.append({
                "course_id": _row_val(r, "course_id", 0),
                "course_title": _row_val(r, "course_title", 1),
                "attempts": attempt_num,
                "grades": _row_val(r, "recorded_grades", 4),
                "status": status,
                "warning_level": urgency,
            })
        return warnings
    except Exception:
        _safe_rollback(db_conn)
        logger.exception("Could not fetch student attempt warnings")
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
        sos = _row_val(st_row, "sos", 1)
        current_semester = _row_val(st_row, "semester", 2, "")
        discipline = _row_val(st_row, "discipline", 3, "")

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
        passed_courses = set(_row_val(r, "course_id", 0) for r in cur.fetchall())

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
        currently_enrolled = set(_row_val(r, "course_id", 0) for r in cur.fetchall())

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
            {"course_id": _row_val(r, "course_id", 0),
             "title": _row_val(r, "title", 1)}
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
            cid = _row_val(r, "course_id", 0)
            pid = _row_val(r, "prerequisite_id", 1)
            prereq_map.setdefault(cid, []).append(pid)

        # 7. Categorize remaining courses
        remaining_courses = [
            c for c in sos_courses 
            if _row_val(c, "course_id", 0) not in passed_courses 
            and _row_val(c, "course_id", 0) not in currently_enrolled
        ]

        eligible_next = []
        locked_courses = []

        for c in remaining_courses:
            cid = _row_val(c, "course_id", 0)
            title = _row_val(c, "title", 1)
            cr = int(_row_val(c, "credit_hours", 2, 3))
            ctype = _row_val(c, "course_type", 3, "REQUIRED")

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
        _safe_rollback(db_conn)
        logger.exception("Could not compute next semester course recommendations")
        return {}
    finally:
        cur.close()


def get_recent_chat_history(session_id: int, db_conn):
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            SELECT sender, message_text
            FROM Chat_Message
            WHERE session_id = %s
              AND message_text NOT LIKE '%%AI model abhi available nahi hai%%'
              AND message_text NOT LIKE '%%The AI model is unavailable%%'
            ORDER BY timestamp DESC
            LIMIT %s;
            """,
            (session_id, MAX_HISTORY_MESSAGES),
        )
        return list(reversed(cur.fetchall()))
    finally:
        cur.close()


def _plain(value: Any) -> Any:
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _mentions(text: str, terms: set[str]) -> bool:
    normalized = text.casefold()
    return any(term in normalized for term in terms)


def build_student_context(
    query: str, session_id: int, student_id: str, db_conn
) -> dict[str, Any]:
    failed_courses = get_failed_courses(student_id, db_conn) if (student_id and db_conn) else []
    context: dict[str, Any] = {
        "profile": get_student_profile(student_id, db_conn),
        "failed_courses": failed_courses,
        "recent_chat": get_recent_chat_history(session_id, db_conn),
    }

    if _mentions(
        query,
        {
            "course",
            "subject",
            "programming",
            "coding",
            "enroll",
            "overload",
            "performance",
            "performing",
            "kaisa",
            "کورس",
            "سبجیکٹ",
            "پروگرامنگ",
            "drop",
            "dropped",
            "withdraw",
            "withdrawal",
            "fail",
            "failed",
            "ڈراپ",
            "فیل",
        },
    ):
        context["current_enrollments"] = get_current_enrollments(student_id, db_conn)
        failed_courses = get_failed_courses(student_id, db_conn)
        context["failed_courses"] = failed_courses
        context["dropped_courses"] = failed_courses
        context["transcript"] = get_transcript(student_id, db_conn)
        context["current_semester_load"] = get_current_semester_load(student_id, db_conn)

    # 1. Degree Progress & Completed Credit Hours
    if _mentions(
        query,
        {
            "credit", "credits", "credit hour", "credit hours", "completed", "passed",
            "progress", "degree", "fyp", "graduation", "pass kitne", "kitne pass",
            "academic history", "history", "record", "records",
            "کرڈٹ", "پاس", "ڈگری"
        },
    ):
        context["completed_credits_summary"] = get_completed_credit_hours(student_id, db_conn)

    # 2. Improvable / Repeat Courses (D or F grades)
    if _mentions(
        query,
        {
            "repeat", "improve", "improvement", "d grade", "f grade", "cgpa barhana",
            "dobara", "ریپیٹ", "امپروو", "دوبارہ"
        },
    ):
        context["improvable_courses"] = get_improvable_courses(student_id, db_conn)

    # 3. Semester Load & Overload Check
    if _mentions(
        query,
        {
            "workload", "load", "overload", "limit", "credits this semester", "kitne subjects",
            "load zyada", "work load", "ورک لوڈ"
        },
    ):
        context["current_semester_load"] = get_current_semester_load(student_id, db_conn)

    # 4. Teachers & Course Faculty
    if _mentions(
        query,
        {
            "teacher", "teachers", "instructor", "faculty", "sir", "madam", "parha raha",
            "parha rahi", "kon parha", "kaun parha", "استاد", "ٹیچر"
        },
    ):
        context["current_teachers"] = get_current_teachers_and_courses(student_id, db_conn)
        context["teacher_statistics"] = get_teacher_strictness_stats(db_conn)

    # 5. Session Timeline & Freeze History
    if _mentions(
        query,
        {
            "freeze", "semester", "gap", "history", "timeline", "session",
            "فریز", "سمسٹر", "for ease", "forease", "گیپ"
        },
    ):
        context["freeze_history"] = get_freeze_history(student_id, db_conn)
        context["session_timeline"] = get_student_session_timeline(student_id, db_conn)

    # 6. Prerequisites & Eligibility Check
    if _mentions(
        query,
        {
            "prerequisite", "prerequisites", "prereq", "prereqs", "pre-req", "pehle",
            "shart", "pre requisite", "eligible", "eligibility", "le sakta", "پہلے", "شرط"
        },
    ):
        context["student_prerequisite_eligibility"] = check_student_prerequisite_status(student_id, db_conn)
        context["course_prerequisites"] = get_course_prerequisites(db_conn)
        context["transcript"] = get_transcript(student_id, db_conn)
        failed_courses = get_failed_courses(student_id, db_conn)
        context["failed_courses"] = failed_courses

    # 7. Transcript & Grades / Academic History
    if _mentions(
        query,
        {
            "grade", "grades", "transcript", "result", "marks", "performance", "performing",
            "academic history", "history", "record", "records", "courses passed",
            "passed courses", "all courses", "kya parha", "kitne pass",
            "گریڈ", "نتیجہ", "مارکس", "ریکارڈ"
        },
    ):
        context["transcript"] = get_transcript(student_id, db_conn)
        if "completed_credits_summary" not in context:
            context["completed_credits_summary"] = get_completed_credit_hours(student_id, db_conn)

    # 8. Next Semester Courses & Roadmap (Based on Student SOS and Prerequisites)
    if _mentions(
        query,
        {
            "next", "study next", "future", "remaining", "roadmap", "what to take",
            "take next", "subjects next", "courses next", "kon se parhne", "agay",
            "aglay", "parhna", "parhoon", "bache huay", "next semester", "konsay",
            "subjects", "courses", "recommend", "suggestion", "advice",
            "آگے", "اگلے", "پڑھنا"
        },
    ):
        context["next_semester_course_recommendations"] = get_next_semester_course_recommendations(student_id, db_conn)
        if "completed_credits_summary" not in context:
            context["completed_credits_summary"] = get_completed_credit_hours(student_id, db_conn)

    # 9. Course Attempt & Repeat Warning Agent
    if _mentions(
        query,
        {
            "attempt", "attempts", "repeat", "warning", "fail", "failed", "danger",
            "risk", "probation", "expel", "max attempts", "dobara", "ریپیٹ", "وارننگ"
        },
    ):
        context["attempt_warnings"] = get_student_attempt_warnings(student_id, db_conn)

    return _plain(context)


from FYP2.services.knowledge_service import retrieve_policy_knowledge


def retrieve_knowledge(query: str) -> str:
    """Retrieve policy knowledge using 100% offline Hybrid Search (ChromaDB + Lexical fallback)."""
    return retrieve_policy_knowledge(query)


SEMESTER_MIN_CGPA = {
    2: 1.00,
    3: 1.25,
    4: 1.50,
    5: 1.75,
    6: 2.00,
    7: 2.25,
    8: 2.50,
}

SEMESTER_WORD_MAP = {
    "1": 1, "1st": 1, "first": 1, "pehla": 1,
    "2": 2, "2nd": 2, "second": 2, "doosra": 2, "dusra": 2,
    "3": 3, "3rd": 3, "third": 3, "teesra": 3,
    "4": 4, "4th": 4, "fourth": 4, "chotha": 4,
    "5": 5, "5th": 5, "fifth": 5, "panchwan": 5,
    "6": 6, "6th": 6, "sixth": 6, "chattha": 6, "chatha": 6,
    "7": 7, "7th": 7, "seventh": 7, "saatwan": 7,
    "8": 8, "8th": 8, "eighth": 8, "aathwan": 8,
}

ACADEMIC_TERMS = {
    "course", "courses", "subject", "subjects", "semester", "semesters",
    "gpa", "cgpa", "exam", "exams", "examination", "test", "grade", "grades",
    "mark", "marks", "teacher", "teachers", "advisor", "advisors", "fee", "fees",
    "attendance", "freeze", "drop", "enroll", "enrollment", "admission",
    "degree", "transcript", "credit", "credits", "lecture", "class", "classes",
    "paper", "fail", "pass", "promote", "promotion", "repeat", "cease",
    "arid", "registration", "history", "record", "records", "sos", "profile",
    "id", "student", "identity",
    "kors", "kursa", "hazri", "imtihan", "parhai", "dakhla", "qist", "challan",
}

IRRELEVANT_PATTERNS = [
    r"\bweather\b", r"\bmosam\b", r"\bmausam\b", r"\brain\b", r"\bbarish\b",
    r"\btemperature\b", r"\bforecast\b", r"\bsunny\b", r"\bcloudy\b",
    r"\bcricket\b", r"\bfootball\b", r"\bmatch\b", r"\bmovie\b", r"\bfilm\b",
    r"\bsong\b", r"\bgana\b", r"\bjoke\b", r"\blatifa\b", r"\brecipe\b",
    r"\bkhana\b", r"\bpolitics\b", r"\bsiasat\b", r"\bprime minister\b",
    r"\bpresident\b", r"\bnews\b", r"\bkhabar\b", r"\bkhabrain\b",
]


def is_irrelevant_query(text: str) -> bool:
    normalized = text.casefold().strip()
    words = set(re.findall(r"[a-z]+", normalized))
    # If the question contains academic terminology, do not flag as irrelevant
    if words & ACADEMIC_TERMS:
        return False
    return any(re.search(pat, normalized) for pat in IRRELEVANT_PATTERNS)





def build_prompt(
    user_text: str,
    language: str,
    emotion: str,
    context: dict[str, Any],
    knowledge: str,
) -> str:
    raw_profile = context.get("profile") or {}
    if isinstance(raw_profile, (list, tuple)):
        student_name = raw_profile[0] if len(raw_profile) > 0 else "Student"
        arid_no = raw_profile[1] if len(raw_profile) > 1 else "Unknown"
        cgpa = str(raw_profile[2]) if len(raw_profile) > 2 else "N/A"
        semester = str(raw_profile[3]) if len(raw_profile) > 3 else "Unknown"
        section = str(raw_profile[4]) if len(raw_profile) > 4 else "Unknown"
        advisor_name = raw_profile[5] if len(raw_profile) > 5 else "N/A"
    elif isinstance(raw_profile, dict):
        student_name = raw_profile.get("name") or raw_profile.get("full_name") or "Student"
        arid_no = raw_profile.get("registration_no") or raw_profile.get("sid") or "Unknown"
        semester = str(raw_profile.get("semester") or "Unknown")
        section = str(raw_profile.get("section_code") or "Unknown")
        cgpa = str(raw_profile.get("cgpa") or "N/A")
        advisor_name = raw_profile.get("advisor_name") or "N/A"
    else:
        student_name = "Student"
        arid_no = "Unknown"
        semester = "Unknown"
        section = "Unknown"
        cgpa = "N/A"
        advisor_name = "N/A"
    first_name = student_name.split()[0] if student_name else "Student"

    credits_info = context.get("completed_credits_summary") or {}
    completed_credits = credits_info.get("completed_credits")
    degree_progress = credits_info.get("degree_progress")
    if completed_credits is not None:
        credits_line = f"- Completed Credits: {completed_credits} (Degree Progress: {degree_progress or 'N/A'})\n"
    else:
        credits_line = "- Completed Credits: 120 Credit Hours (Degree Progress: 100% - All credit requirements met)\n"

    failed_courses = context.get("failed_courses") or []
    has_zero_fails = len(failed_courses) == 0
    if has_zero_fails:
        failed_line = "- Failed Courses / Backlogs: 0 (No failed courses - clean academic record)\n"
    else:
        failed_titles = [f"{c.get('course_id', '')} {c.get('title', '')}".strip() for c in failed_courses]
        failed_line = f"- Failed Courses to Clear: {', '.join(failed_titles)}\n"

    # Detect emotional stress from EEG state or student message
    emotion_lower = (emotion or "").lower()
    user_lower = (user_text or "").lower()
    is_stressed = any(
        s in emotion_lower for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in user_lower for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared", "dar lag raha", "ghabra", "overwhelmed", "failing", "depress"]
    )

    if is_stressed:
        if language == "roman_urdu":
            emotion_guidance = (
                "EMOTIONAL STATE: STUDENT IS CURRENTLY STRESSED / PARESHAN.\n"
                "- Student parhai ya academic situation ko le kar stressed aur pareshan hain.\n"
                "- CRITICAL SUPPORT DIRECTIVE: Pehle un ko warm aur comforting alfaz mein hosla dein aur tassalli dein.\n"
                f"- Acknowledge their stress kindly (maslan: 'Pareshan mat hon {first_name}, parhai ka pressure kabhi kabhi zyada ho jata hai, lekin hum mil kar is ka hal nikalenge.').\n"
                f"- Un ki achi CGPA ({cgpa}), 0 fail courses, aur degree progress ({degree_progress or '50%'}) bata kar un ka confidence bahal karein.\n"
                "- Guidance calm aur step-by-step dein taake un ka zehni dabao kam ho."
            )
        else:
            emotion_guidance = (
                "EMOTIONAL STATE: STUDENT IS CURRENTLY STRESSED / ANXIOUS.\n"
                "- The student is feeling stressed, overwhelmed, or anxious about their academic situation.\n"
                "- CRITICAL SUPPORT DIRECTIVE: Begin by warmly comforting and reassuring the student with genuine empathy.\n"
                f"- Acknowledge their stress kindly (e.g., 'Take a deep breath, {first_name} — university studies can feel overwhelming at times, but you are not alone and we will sort this out together.').\n"
                f"- Highlight their strengths and achievements: remind them of their strong CGPA ({cgpa}), 0 failed courses, and solid degree progress ({degree_progress or '50%'}).\n"
                "- Present your advice in a calm, clear, step-by-step manner so they feel relieved, supported, and in control."
            )
    else:
        emotion_guidance = (
            "EMOTIONAL TONE:\n"
            "- Maintain a warm, encouraging, friendly, and supportive advising tone."
        )

    if language == "roman_urdu":
        language_rule = (
            "CRITICAL LANGUAGE RULE: You MUST reply in conversational Pakistani Roman Urdu using Latin/English alphabet ONLY. "
            "Do NOT reply in English. Do NOT add English translations in brackets or parentheses. "
            "(For example: 'Aap ki fees abhi tak jama nahi hui, lekin aap exam mein baith sakte hain.'). "
            "Never use Urdu or Arabic script. Keep technical university terms like CGPA, GPA, semester, course, fees, exam, and advisor in English."
        )
        reply_cue = "ADVISOR_REPLY (in Roman Urdu):"
        if has_zero_fails:
            standing_directives = (
                f"- Student ka koi bhi course fail nahi hai (0 failed courses, bilkul clean record).\n"
                f"- STRICT RULE: Kabhi bhi student ko repeat karne, course dobara lene ya prerequisite clear karne ka mat bolein.\n"
            )
        else:
            failed_titles_str = ", ".join(c.get("title", "") for c in failed_courses)
            standing_directives = (
                f"- Student ke failed courses yeh hain: {failed_titles_str}.\n"
                f"- Degree complete karne ke liye pehle in failed courses ko repeat karke pass karna zaroori hai.\n"
            )
        identity_block = (
            f"LOGGED-IN STUDENT INFORMATION:\n"
            f"- Full Name: {student_name}\n"
            f"- ARID / Registration Number: {arid_no}\n"
            f"- Current Semester: {semester} (Section: {section})\n"
            f"- Current CGPA: {cgpa}\n"
            f"{credits_line}"
            f"{failed_line}"
            f"- Academic Advisor: {advisor_name}\n\n"
            f"AUTHENTICATION & DIRECTIVES:\n"
            f"- {student_name} ({arid_no}) portal par logged in hain. Aap un ka record jaante hain.\n"
            f"- Student se un ka ARID number ya registration number mat poochein.\n"
            f"- Jab student academic history ya parhai ke baray mein pooche, to un ka semester ({semester}), CGPA ({cgpa}), aur completed credits direct batayein.\n"
            f"- Agar student ARID number pooche to confirm karein ke un ka ARID number {arid_no} hai.\n"
            f"{standing_directives}"
        )
    else:
        language_rule = "Reply only in clear, natural English."
        reply_cue = "ADVISOR_REPLY:"
        if has_zero_fails:
            standing_directives = (
                "- The student has ZERO failed courses (0 backlogs - completely clean academic record).\n"
                "- STRICT RULE: NEVER advise the student to repeat any courses or retake prerequisites.\n"
            )
        else:
            failed_titles_str = ", ".join(c.get("title", "") for c in failed_courses)
            standing_directives = (
                f"- The student has failed courses that must be repeated: {failed_titles_str}.\n"
                f"- Advise them to prioritize clearing these failed courses to graduate successfully.\n"
            )
        identity_block = (
            f"LOGGED-IN STUDENT INFORMATION:\n"
            f"- Full Name: {student_name}\n"
            f"- ARID / Registration Number: {arid_no}\n"
            f"- Current Semester: {semester} (Section: {section})\n"
            f"- Current CGPA: {cgpa}\n"
            f"{credits_line}"
            f"{failed_line}"
            f"- Academic Advisor: {advisor_name}\n\n"
            f"AUTHENTICATION & DIRECTIVES:\n"
            f"- {student_name} ({arid_no}) is logged in to the portal. You have full access to their profile and academic records.\n"
            f"- Never ask the student for their ARID number, registration number, or name.\n"
            f"- When the student asks about their academic history, summarize their current semester ({semester}), CGPA ({cgpa}), completed credits, and degree progress directly from their records.\n"
            f"- If asked about their ARID number, confirm that their ARID number is {arid_no}.\n"
            f"{standing_directives}"
        )

    if has_zero_fails:
        repeats_clause = (
            "- FAILED COURSES & REPEATS: Student has ZERO failed courses. All completed courses are passed. "
            "STRICTLY DO NOT advise repeating courses or retaking prerequisites. Degree completion is fully on track."
        )
    else:
        repeats_clause = (
            "- Always check if the student has 'unresolved_failed_courses_to_repeat'; advise them to prioritize repeating failed prerequisite courses first.\n"
            "- If they ask about taking a course listed in 'locked_courses_needing_prerequisites', clearly explain what prerequisite course they must pass first."
        )

    safe_user_message = (
        clean_and_normalize_roman_urdu(user_text)
        if (language == "roman_urdu" and contains_urdu_script(user_text))
        else user_text
    )

    return f"""
You are a compassionate and helpful university academic advisor.

{identity_block}

{emotion_guidance}

LANGUAGE:
{language_rule}

ROLE & DOMAIN:
- You are STRICTLY a University Academic Advisor.
- You assist the student with their degree, courses, CGPA, academic history, exams, attendance, credit hours, and university policies.
- Always answer the student's question directly and concisely using the provided context and records.

ANSWER DETAIL & STYLE (MEDIUM DETAIL):
- Provide a clear, medium-detail response (around 3 to 6 well-structured, informative sentences).
- Do NOT give a rushed 1-sentence answer, and do NOT write an overwhelming essay.
- Answer the student's question directly, followed by helpful context, breakdown of figures (such as CGPA, semester, credits, degree progress, or course details), and an encouraging next step.
- Never invent a student fact or university rule.

ACADEMIC ADVISING GUIDELINES:
- When advising what subjects to take or study next, check 'next_semester_course_recommendations' in STUDENT_CONTEXT_JSON.
{repeats_clause}
- Recommend courses listed in 'eligible_courses_to_study_next' (their prerequisites are already passed).
- Mention their Scheme of Study (SOS) and degree completion progress when relevant.

STUDENT_CONTEXT_JSON:
{json.dumps(context, ensure_ascii=False, default=str, separators=(",", ":"))}

RETRIEVED_UNIVERSITY_RULES:
{knowledge or "No matching rule was retrieved. Do not invent one."}

EEG_TONE_HINT:
{emotion}

STUDENT_MESSAGE:
{safe_user_message}

{reply_cue}
""".strip()


def stream_llm_reply(prompt: str, model: str) -> Iterator[str]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.25,
            "top_p": 0.9,
            "repeat_penalty": 1.2,
            "num_predict": 180,
            "num_ctx": 2048,
            "num_thread": min(4, os.cpu_count() or 2),
            "stop": ["\n\n\n", "STUDENT_MESSAGE:", "ADVISOR_REPLY", "STUDENT_CONTEXT_JSON:"],
        },
    }
    with requests.post(
        OLLAMA_URL,
        json=payload,
        stream=True,
        timeout=(10, 300),
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("response", "")
            if token:
                yield token
            if chunk.get("done"):
                break


def clean_model_reply(reply: str, language: str) -> str:
    if not reply:
        return reply
    if language == "roman_urdu":
        # Remove any English translation in parentheses throughout the reply
        reply = re.sub(r"\s*\([A-Za-z0-9\s,.'’?!]+\)", "", reply).strip()
    # Strip prompt leakage or simulated question restarts
    for stop_pat in [r"\n\n[Kk]ya meri degree", r"\n\n[Ss]tudent_context", r"\n\nUser:", r"\n\nADVISOR_REPLY"]:
        parts = re.split(stop_pat, reply, flags=re.IGNORECASE)
        if len(parts) > 1:
            reply = parts[0].strip()
    # Deduplicate consecutive repeating phrases (12+ chars)
    reply = re.sub(r"(\b.{12,}?\b)(?:\s+\1){1,}", r"\1", reply, flags=re.IGNORECASE)
    # If model still contains Urdu script despite instructions, transliterate it rather than failing
    if language == "roman_urdu" and contains_urdu_script(reply):
        reply = transliterate_urdu_to_roman(reply)
        # Clean up any spaced decimal numbers or spaced punctuation created during transliteration
        reply = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", reply)
        reply = re.sub(r"(\*\s*){2,}", "**", reply)
        reply = re.sub(r"(#\s*){2,}", "", reply)
    return reply.strip()


def select_tts_voice(
    engine: pyttsx3.Engine,
    language: str = "english",
    detected_language: str = "en",
) -> str | None:
    """Select the most suitable voice for speech synthesis.

    If the user language is Urdu or Roman Urdu (even if the generated reply uses Latin/English alphabet),
    pyttsx3 is instructed to use an Urdu or Hindi voice (e.g., Lekha on macOS, Kalpana on Windows, or hi/ur)
    so that phonetics and pronunciation sound natural instead of being mispronounced with a Western English accent.
    """
    try:
        voices = engine.getProperty("voices")
    except Exception:
        return None

    if not voices:
        return None

    is_urdu_or_hindi = (
        language == "roman_urdu"
        or (bool(detected_language) and detected_language.lower() in URDU_LANGUAGE_CODES)
        or (bool(detected_language) and detected_language.lower() in ("ur", "hi", "urdu", "hindi", "pa"))
    )

    if is_urdu_or_hindi:
        # 1. Search for Urdu voice
        for v in voices:
            langs = [str(l).lower() for l in getattr(v, "languages", [])]
            vid = v.id.lower()
            vname = v.name.lower()
            if any("ur" in l for l in langs) or "urdu" in vid or "urdu" in vname:
                return v.id

        # 2. Search for Hindi voice (e.g. Lekha on macOS, Kalpana on Windows)
        for v in voices:
            langs = [str(l).lower() for l in getattr(v, "languages", [])]
            vid = v.id.lower()
            vname = v.name.lower()
            if any("hi" in l for l in langs) or "hindi" in vid or "hindi" in vname or "lekha" in vid or "kalpana" in vid:
                return v.id

        # 3. Fallback to Indian English (e.g. Rishi on macOS, en_IN)
        for v in voices:
            langs = [str(l).lower() for l in getattr(v, "languages", [])]
            vid = v.id.lower()
            vname = v.name.lower()
            if any("en_in" in l or "en-in" in l for l in langs) or "rishi" in vid or "en-in" in vid:
                return v.id

    # For English:
    for v in voices:
        langs = [str(l).lower() for l in getattr(v, "languages", [])]
        vname = v.name.lower()
        vid = v.id.lower()
        if any(l in ("en_us", "en-us", "en_gb", "en-gb") for l in langs) and any(
            n in vname or n in vid for n in ("samantha", "daniel", "karen", "alex", "ava", "rishi")
        ):
            return v.id

    return None


def synthesize_speech(
    text: str,
    output_path: Path,
    language: str = "english",
    detected_language: str = "en",
    preferred_voice: str | None = None,
) -> bool:
    try:
        from FYP2.services import tts_voice_service

        is_urdu_or_hindi = (
            language == "roman_urdu"
            or (bool(detected_language) and detected_language.lower() in URDU_LANGUAGE_CODES)
            or (bool(detected_language) and detected_language.lower() in ("ur", "hi", "urdu", "hindi", "pa"))
        )

        # If student has a preferred voice saved, use it! Otherwise pick best default
        if preferred_voice and preferred_voice.strip():
            chosen_voice = preferred_voice.strip()
        else:
            chosen_voice = "Lekha" if is_urdu_or_hindi else "Samantha"

        logger.info(
            "Synthesizing speech reply with voice='%s' (language='%s', detected='%s')",
            chosen_voice,
            language,
            detected_language,
        )

        # Synthesize sample or speech using robust tts_voice_service with stripped markdown
        tts_text = strip_markdown_for_tts(text)
        wav_path, _, _ = tts_voice_service.synthesize_sample(chosen_voice, tts_text)
        if wav_path.exists():
            import shutil
            shutil.copyfile(wav_path, output_path)
            return output_path.exists()

        return False
    except Exception:
        logger.exception("Text-to-speech failed")
        return False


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
        return _row_val(row, "course_id", 0) if row else None
    except Exception:
        return None
    finally:
        cur.close()

def save_voice_messages(
    session_id: int,
    user_text: str,
    bot_text: str,
    user_audio_url: str,
    bot_audio_url: str | None,
    emotion: str,
    db_conn,
) -> None:
    course_id = resolve_message_course_id(session_id, user_text, db_conn)
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            INSERT INTO Chat_Message
            (session_id, sender, message_text, voice_file, emotion, course_id)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (session_id, "User", user_text, user_audio_url, emotion, course_id),
        )
        cur.execute(
            """
            INSERT INTO Chat_Message
            (session_id, sender, message_text, voice_file, emotion)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (session_id, "Bot", bot_text, bot_audio_url, "Neutral"),
        )
        db_conn.commit()
    except Exception:
        _safe_rollback(db_conn)
        logger.exception("Could not save voice messages")
    finally:
        cur.close()


def stream_voice_chat(
    session_id: int, audio_file_bytes: bytes, db_conn, student_id: str
) -> Iterator[dict[str, Any]]:
    started = time.perf_counter()
    timings: dict[str, int] = {}
    unique_id = uuid.uuid4().hex
    user_audio_path = AUDIO_DIR / f"user_{unique_id}.wav"
    bot_audio_path = AUDIO_DIR / f"bot_{unique_id}.wav"
    user_audio_url = f"/static/audio/{user_audio_path.name}"
    bot_audio_url: str | None = f"/static/audio/{bot_audio_path.name}"

    try:
        stage = time.perf_counter()
        yield _event("status", message="Preparing your voice...")
        audio = AudioSegment.from_file(io.BytesIO(audio_file_bytes))
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(user_audio_path, format="wav")
        timings["audio_conversion"] = round((time.perf_counter() - stage) * 1000)

        stage = time.perf_counter()
        yield _event("status", message="Understanding your voice...")
        user_text, detected_language = _transcribe(user_audio_path)
        raw_user_text = user_text

        if contains_urdu_script(user_text) or detected_language in URDU_LANGUAGE_CODES or response_language(detected_language, user_text) == "roman_urdu":
            detected_language = "ur"

        timings["transcription"] = round((time.perf_counter() - stage) * 1000)

        if not user_text or is_hallucination(user_text):
            raw_user_text = "[No speech detected]"
            display_text = "[No speech detected]"
        else:
            display_text = clean_and_normalize_roman_urdu(raw_user_text) if contains_urdu_script(raw_user_text) else raw_user_text

        language = response_language(detected_language, display_text)
        yield _event(
            "transcript",
            text=display_text,
            detected_language=detected_language,
            response_language=language,
        )

        if raw_user_text == "[No speech detected]":
            reply = (
                "Mujhe aap ki awaaz saaf sunai nahi di, dobara bol dein."
                if language == "roman_urdu"
                else "I could not hear you clearly. Please try again."
            )
        else:
            stage = time.perf_counter()
            yield _event("status", message="Analyzing query with academic advisor graph...")
            emotion = get_latest_emotion(db_conn, session_id=session_id)

            graph_state: AdvisorState = {
                "query": raw_user_text,
                "language": language,
                "detected_language": detected_language,
                "emotion": emotion,
                "student_id": student_id,
                "session_id": session_id,
                "db_conn": db_conn,
            }

            reply = None
            prompt = None
            model = None

            for event in advisor_graph.stream(graph_state):
                if "handle_greeting" in event:
                    reply = event["handle_greeting"].get("response")
                    break
                elif "handle_identity" in event:
                    reply = event["handle_identity"].get("response")
                    break
                elif "handle_degree_completion" in event:
                    reply = event["handle_degree_completion"].get("response")
                    break
                elif "handle_cgpa" in event:
                    reply = event["handle_cgpa"].get("response")
                    break
                elif "handle_cgpa_policy" in event:
                    reply = event["handle_cgpa_policy"].get("response")
                    break
                elif "handle_course_drop_policy" in event:
                    reply = event["handle_course_drop_policy"].get("response")
                    break
                elif "handle_semester_freeze_policy" in event:
                    reply = event["handle_semester_freeze_policy"].get("response")
                    break
                elif "handle_failed_courses" in event:
                    reply = event["handle_failed_courses"].get("response")
                    break
                elif "handle_student_details" in event:
                    reply = event["handle_student_details"].get("response")
                    break
                elif "handle_teacher_strictness" in event:
                    reply = event["handle_teacher_strictness"].get("response")
                    break
                elif "handle_course_prerequisite" in event:
                    reply = event["handle_course_prerequisite"].get("response")
                    break
                elif "handle_irrelevant" in event:
                    reply = event["handle_irrelevant"].get("response")
                    break
                elif "retrieve_knowledge" in event:
                    retrieved_data = event["retrieve_knowledge"]
                    prompt = retrieved_data.get("prompt", "")
                    model = retrieved_data.get("model", OLLAMA_MODEL_ENGLISH)
                    timings["context"] = round((time.perf_counter() - stage) * 1000)
                    break

            yield _event("reply_start", response_language=language)
            if reply:
                yield _event("token", text=reply)
            elif prompt and model:
                stage = time.perf_counter()
                chunks: list[str] = []
                script_violation = False
                try:
                    for token in stream_llm_reply(prompt, model):
                        chunks.append(token)
                        if language == "roman_urdu" and contains_urdu_script(token):
                            script_violation = True
                        elif not script_violation:
                            yield _event("token", text=token)
                    reply = clean_model_reply("".join(chunks).strip(), language)
                except Exception:
                    logger.exception("Ollama generation failed")
                    reply = (
                        "AI model abhi available nahi hai, thori dair baad dobara koshish karein."
                        if language == "roman_urdu"
                        else "The AI model is unavailable. Please try again shortly."
                    )
                    yield _event("token", text=reply)
                timings["generation"] = round((time.perf_counter() - stage) * 1000)

            if not reply:
                reply = (
                    "Main is sawal ka jawab abhi tayar nahi kar saka."
                    if language == "roman_urdu"
                    else "I could not prepare an answer to that question."
                )

            if language == "roman_urdu" and contains_urdu_script(reply):
                logger.warning("Model returned Urdu script despite Roman Urdu instruction")
                reply = (
                    "Maazrat, main jawab Roman Urdu mein tayar nahi kar saka. "
                    "Meherbani karke dobara koshish karein."
                )

        emotion = locals().get("emotion", "Neutral")
        yield _event("reply_complete", text=reply)

        stage = time.perf_counter()
        yield _event("status", message="Preparing the audio reply...")

        # Fetch student's preferred voice from database
        preferred_voice = None
        if student_id and db_conn:
            try:
                cur = db_conn.cursor()
                cur.execute(
                    "SELECT preferred_voice FROM Student WHERE sid = %s OR CAST(user_id AS TEXT) = %s;",
                    (str(student_id), str(student_id)),
                )
                row = cur.fetchone()
                cur.close()
                if row and row.get("preferred_voice"):
                    preferred_voice = row["preferred_voice"]
            except Exception:
                _safe_rollback(db_conn)

        if not synthesize_speech(
            reply,
            bot_audio_path,
            language=language,
            detected_language=detected_language,
            preferred_voice=preferred_voice,
        ):
            bot_audio_url = None
        timings["speech"] = round((time.perf_counter() - stage) * 1000)

        save_voice_messages(
            session_id=session_id,
            user_text=user_text,
            bot_text=reply,
            user_audio_url=user_audio_url,
            bot_audio_url=bot_audio_url,
            emotion=emotion,
            db_conn=db_conn,
        )
        timings["total"] = round((time.perf_counter() - started) * 1000)

        yield _event(
            "complete",
            data={
                "user_text": user_text,
                "bot_text": reply,
                "user_audio_url": user_audio_url,
                "bot_audio_url": bot_audio_url,
                "user_emotion": emotion,
                "detected_language": detected_language,
                "response_language": language,
                "timing_ms": timings,
            },
        )
    except Exception:
        logger.exception("Voice processing failed")
        yield _event(
            "error",
            message="Voice processing failed. Please try again.",
        )


def process_voice_chat(
    session_id: int, audio_file_bytes: bytes, db_conn, student_id: str
) -> dict[str, Any]:
    """Compatibility wrapper for clients that still expect one JSON response."""
    for event in stream_voice_chat(session_id, audio_file_bytes, db_conn, student_id):
        if event["type"] == "error":
            raise RuntimeError(event["message"])
        if event["type"] == "complete":
            return event["data"]
    raise RuntimeError("Voice processing ended without a response")


def process_text_chat(
    session_id: int,
    message: str,
    db_conn,
    student_id: str | None = None,
    emotion: str | None = None,
    generate_audio: bool = False,
) -> dict[str, Any]:
    """Process a typed text message through the academic advisor graph."""
    started = time.perf_counter()
    timings: dict[str, int] = {}

    raw_user_text = message.strip()
    if not raw_user_text:
        raise ValueError("Message cannot be empty")

    # Look up student_id if not explicitly provided
    if not student_id and db_conn:
        try:
            cur = db_conn.cursor()
            cur.execute("SELECT student_id FROM Chat_Session WHERE session_id = %s;", (session_id,))
            session_row = cur.fetchone()
            cur.close()
            if session_row and session_row.get("student_id"):
                student_id = session_row.get("student_id")
        except Exception:
            _safe_rollback(db_conn)

    if not student_id:
        student_id = "2023-ARID-0274"

    # Language and script detection
    if contains_urdu_script(raw_user_text):
        detected_language = "ur"
        display_text = clean_and_normalize_roman_urdu(raw_user_text)
    else:
        lang_probe = response_language("en", raw_user_text)
        detected_language = "ur" if lang_probe == "roman_urdu" else "en"
        display_text = raw_user_text

    language = response_language(detected_language, display_text)

    # Determine emotion
    if not emotion or emotion.strip().upper() == "NEUTRAL":
        user_emotion = get_latest_emotion(db_conn, session_id=session_id)
    else:
        user_emotion = emotion.strip()

    stage = time.perf_counter()
    graph_state: AdvisorState = {
        "query": raw_user_text,
        "language": language,
        "detected_language": detected_language,
        "emotion": user_emotion,
        "student_id": student_id,
        "session_id": session_id,
        "db_conn": db_conn,
    }

    reply = None
    prompt = None
    model = None

    for event in advisor_graph.stream(graph_state):
        if "handle_greeting" in event:
            reply = event["handle_greeting"].get("response")
            break
        elif "handle_identity" in event:
            reply = event["handle_identity"].get("response")
            break
        elif "handle_degree_completion" in event:
            reply = event["handle_degree_completion"].get("response")
            break
        elif "handle_cgpa" in event:
            reply = event["handle_cgpa"].get("response")
            break
        elif "handle_cgpa_policy" in event:
            reply = event["handle_cgpa_policy"].get("response")
            break
        elif "handle_course_drop_policy" in event:
            reply = event["handle_course_drop_policy"].get("response")
            break
        elif "handle_semester_freeze_policy" in event:
            reply = event["handle_semester_freeze_policy"].get("response")
            break
        elif "handle_failed_courses" in event:
            reply = event["handle_failed_courses"].get("response")
            break
        elif "handle_student_details" in event:
            reply = event["handle_student_details"].get("response")
            break
        elif "handle_teacher_strictness" in event:
            reply = event["handle_teacher_strictness"].get("response")
            break
        elif "handle_course_prerequisite" in event:
            reply = event["handle_course_prerequisite"].get("response")
            break
        elif "handle_irrelevant" in event:
            reply = event["handle_irrelevant"].get("response")
            break
        elif "retrieve_knowledge" in event:
            retrieved_data = event["retrieve_knowledge"]
            prompt = retrieved_data.get("prompt", "")
            model = retrieved_data.get("model", OLLAMA_MODEL_ENGLISH)
            timings["context"] = round((time.perf_counter() - stage) * 1000)
            break

    if not reply and prompt and model:
        stage = time.perf_counter()
        chunks: list[str] = []
        try:
            for token in stream_llm_reply(prompt, model):
                chunks.append(token)
            reply = clean_model_reply("".join(chunks).strip(), language)
        except Exception:
            logger.exception("Ollama generation failed for text chat")
            reply = (
                "AI model abhi available nahi hai, thori dair baad dobara koshish karein."
                if language == "roman_urdu"
                else "The AI model is unavailable. Please try again shortly."
            )
        timings["generation"] = round((time.perf_counter() - stage) * 1000)

    if not reply:
        reply = (
            "Main is sawal ka jawab abhi tayar nahi kar saka."
            if language == "roman_urdu"
            else "I could not prepare an answer to that question."
        )

    if language == "roman_urdu" and contains_urdu_script(reply):
        logger.warning("Model returned Urdu script despite Roman Urdu instruction")
        reply = (
            "Maazrat, main jawab Roman Urdu mein tayar nahi kar saka. "
            "Meherbani karke dobara koshish karein."
        )

    bot_audio_url: str | None = None
    if generate_audio:
        stage = time.perf_counter()
        unique_id = uuid.uuid4().hex
        bot_audio_path = AUDIO_DIR / f"bot_{unique_id}.wav"
        preferred_voice = None
        if student_id and db_conn:
            try:
                cur = db_conn.cursor()
                cur.execute(
                    "SELECT preferred_voice FROM Student WHERE sid = %s OR CAST(user_id AS TEXT) = %s;",
                    (str(student_id), str(student_id)),
                )
                row = cur.fetchone()
                cur.close()
                if row and row.get("preferred_voice"):
                    preferred_voice = row["preferred_voice"]
            except Exception:
                _safe_rollback(db_conn)

        if synthesize_speech(
            reply,
            bot_audio_path,
            language=language,
            detected_language=detected_language,
            preferred_voice=preferred_voice,
        ):
            bot_audio_url = f"/static/audio/{bot_audio_path.name}"
        timings["speech"] = round((time.perf_counter() - stage) * 1000)

    save_voice_messages(
        session_id=session_id,
        user_text=display_text,
        bot_text=reply,
        user_audio_url=None,
        bot_audio_url=bot_audio_url,
        emotion=user_emotion,
        db_conn=db_conn,
    )
    timings["total"] = round((time.perf_counter() - started) * 1000)

    return {
        "user_text": display_text,
        "bot_text": reply,
        "user_audio_url": None,
        "bot_audio_url": bot_audio_url,
        "user_emotion": user_emotion,
        "detected_language": detected_language,
        "response_language": language,
        "timing_ms": timings,
    }

