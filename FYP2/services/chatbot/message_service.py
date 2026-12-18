"""Chat sessions, chat history and message storage for both text and voice."""

from __future__ import annotations

import logging

from FYP2.core.config import MAX_HISTORY_MESSAGES
from FYP2.core.database import safe_rollback
from FYP2.models.chat_models import DEFAULT_SESSION_TITLE
from FYP2.services.analytics.trend_service import classify_topic
from FYP2.services.course_service import resolve_message_course_id

logger = logging.getLogger(__name__)


def get_session_student_id(session_id: int, db_conn) -> str | None:
    cur = db_conn.cursor()
    try:
        cur.execute("SELECT student_id FROM Chat_Session WHERE session_id = %s;", (session_id,))
        session = cur.fetchone()
        return session.get("student_id") if session else None
    finally:
        cur.close()


def session_title(saved_title: str | None, first_message: str | None) -> str:
    """Keep custom titles and turn a student's first message into a short, single line."""
    if saved_title and saved_title.strip().casefold() not in ("", DEFAULT_SESSION_TITLE.casefold()):
        return saved_title

    text = " ".join((first_message or "").split())
    if not text:
        return DEFAULT_SESSION_TITLE
    if len(text) <= 60:
        return text
    end = text.rfind(" ", 0, 60)
    if end < 0:
        end = 59
    return text[:end] + "…"


def get_chat_sessions(student_id: str, db_conn):
    # Staff reports also use Chat_Session.title. Keep message excerpts in student history only.
    cur = db_conn.cursor()
    try:
        query = """
            SELECT session_id, title, start_time, first_message FROM (
                SELECT DISTINCT ON (s.session_id)
                    s.session_id, s.title, s.start_time, m.message_text AS first_message
                FROM Chat_Session s
                LEFT JOIN Chat_Message m ON m.session_id = s.session_id
                    AND m.sender = 'User'
                    AND LOWER(BTRIM(m.message_text, E' \\t\\n\\r')) NOT IN ('', '[no speech detected]')
                WHERE s.student_id = %s
                ORDER BY s.session_id, m.timestamp, m.message_id
            ) AS sessions
            ORDER BY start_time DESC, session_id DESC;
        """
        cur.execute(query, (student_id,))
        sessions = cur.fetchall()
        for session in sessions:
            session["title"] = session_title(session["title"], session.pop("first_message"))
        return sessions
    finally:
        cur.close()


def get_chat_messages(session_id: int, db_conn):
    cur = db_conn.cursor()
    try:
        query = """
            SELECT message_id, sender, message_text, timestamp , emotion,voice_file
            FROM Chat_Message
            WHERE session_id = %s
            ORDER BY timestamp ASC;
        """
        cur.execute(query, (session_id,))
        return cur.fetchall()
    finally:
        cur.close()


def create_chat_session(student_id: str, title: str, db_conn):
    cur = db_conn.cursor()
    try:
        # Insert the record and return the generated fields
        query = """
            INSERT INTO Chat_Session (student_id, title)
            VALUES (%s, %s)
            RETURNING session_id, title, start_time;
        """
        cur.execute(query, (student_id, title))
        new_session = cur.fetchone()

        db_conn.commit()

        return new_session
    except Exception:
        db_conn.rollback()
        raise
    finally:
        cur.close()


def save_chat_message(session_id: int, sender: str, message_text: str, voice_file: str, emotion: str, db_conn):
    topic = classify_topic(message_text) if sender == "User" else None
    course_id = None
    if sender == "User" and message_text:
        course_id = resolve_message_course_id(session_id, message_text, db_conn)

    cur = db_conn.cursor()
    try:
        query = """
            INSERT INTO Chat_Message (session_id, sender, message_text, voice_file, emotion, course_id, topic)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING message_id, sender, message_text, timestamp, emotion, course_id;
        """
        cur.execute(query, (session_id, sender, message_text, voice_file, emotion, course_id, topic))
        new_msg = cur.fetchone()
        db_conn.commit()
        if new_msg:
            return {
                "message_id": new_msg["message_id"],
                "sender": new_msg["sender"],
                "message_text": new_msg["message_text"],
                "timestamp": new_msg["timestamp"],
                "emotion": new_msg["emotion"]
            }
        return None
    except Exception:
        db_conn.rollback()
        raise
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


def save_exchange(
    session_id: int,
    user_text: str,
    bot_text: str,
    user_audio_url: str | None,
    bot_audio_url: str | None,
    emotion: str,
    db_conn,
) -> None:
    course_id = resolve_message_course_id(session_id, user_text, db_conn)
    topic = classify_topic(user_text)
    cur = db_conn.cursor()
    try:
        cur.execute(
            """
            INSERT INTO Chat_Message
            (session_id, sender, message_text, voice_file, emotion, course_id, topic)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            """,
            (session_id, "User", user_text, user_audio_url, emotion, course_id, topic),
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
        safe_rollback(db_conn)
        logger.exception("Could not save chat exchange")
    finally:
        cur.close()
