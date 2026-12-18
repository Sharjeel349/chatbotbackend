def get_chat_sessions(student_id: str, db_conn):
    cur = db_conn.cursor()
    try:
        query = """
            SELECT session_id, title, start_time
            FROM Chat_Session
            WHERE student_id = %s
            ORDER BY start_time DESC;
        """
        cur.execute(query, (student_id,))
        return cur.fetchall()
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

        # You must commit the transaction when inserting data!
        db_conn.commit()

        return new_session
    except Exception as e:
        db_conn.rollback()
        raise e
    finally:
        cur.close()


def save_chat_message(session_id: int, sender: str, message_text: str, voice_file: str, emotion: str, db_conn):
    course_id = None
    if sender == "User" and message_text:
        from FYP2.services.voice_service import resolve_message_course_id
        course_id = resolve_message_course_id(session_id, message_text, db_conn)

    cur = db_conn.cursor()
    try:
        query = """
            INSERT INTO Chat_Message (session_id, sender, message_text, voice_file, emotion, course_id)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING message_id, sender, message_text, timestamp, emotion, course_id;
        """
        cur.execute(query, (session_id, sender, message_text, voice_file, emotion, course_id))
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
    except Exception as e:
        db_conn.rollback()
        raise e
    finally:
        cur.close()