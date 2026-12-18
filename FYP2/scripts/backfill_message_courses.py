"""One-time / idempotent historical backfill to populate Chat_Message.course_id."""

from __future__ import annotations

from datetime import timedelta
from typing import Optional

from FYP2.core.database import get_connection
from FYP2.services.course_service import extract_course_mention, should_inherit_session_course


def backfill_message_courses() -> tuple[int, int]:
    """Populate course_id on historical User Chat_Message rows where it is NULL."""
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute(
            """
            SELECT message_id, session_id, message_text, timestamp
            FROM Chat_Message
            WHERE sender = 'User'
              AND course_id IS NULL
            ORDER BY session_id, message_id;
            """
        )
        rows = cur.fetchall()

        last_session_id: Optional[int] = None
        last_course_id: Optional[str] = None
        last_course_ts = None
        updated = 0

        for row in rows:
            msg_id = row["message_id"]
            session_id = row["session_id"]
            text = (row.get("message_text") or "").strip()
            ts = row.get("timestamp")

            if session_id != last_session_id:
                last_session_id = session_id
                last_course_id = None
                last_course_ts = None

            course_info = extract_course_mention(text, conn) if text else None
            resolved_cid: Optional[str] = course_info["course_id"] if course_info else None

            if resolved_cid:
                last_course_id = resolved_cid
                last_course_ts = ts
            elif (
                last_course_id
                and should_inherit_session_course(text)
                and ts is not None
                and last_course_ts is not None
                and (ts - last_course_ts) <= timedelta(minutes=15)
            ):
                resolved_cid = last_course_id
                last_course_ts = ts

            if resolved_cid:
                cur.execute(
                    "UPDATE Chat_Message SET course_id = %s WHERE message_id = %s;",
                    (resolved_cid, msg_id),
                )
                updated += 1

        conn.commit()
        return len(rows), updated
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
        conn.close()


if __name__ == "__main__":
    scanned, updated_count = backfill_message_courses()
    print(f"Scanned {scanned} messages, updated {updated_count} with course_id.")
