"""Label student questions and summarize them for the assigned advisor."""

from collections import defaultdict
from datetime import date, timedelta
import re
import unicodedata

from FYP2.services.chatbot.intent_service import classify_intent_node
from FYP2.services.voice.roman_urdu_service import contains_urdu_script, transliterate_urdu_to_roman


TOPICS = {
    "course_drop_policy": "Course drop and withdrawal",
    "failed_courses": "Failed courses",
    "semester_freeze_policy": "Semester freeze",
    "course_prerequisite": "Prerequisites",
    "teacher_strictness": "Teacher grading and selection",
    "degree_completion": "Degree completion",
    "cgpa_policy": "CGPA requirements",
    "cgpa": "Personal GPA and CGPA",
    "student_details": "Student profile",
    "other": "Other",
}

# Some policy questions intentionally go to the chatbot's general academic route.
# These rules give them a reporting topic without changing the chatbot's answer.
EXTRA_PATTERNS = {
    "course_drop_policy": r"\b(drop|dropping|withdraw|withdrawal|dropped)\b",
    "failed_courses": r"\b(fail|failed|failing|backlogs?|f grade)\b",
    "semester_freeze_policy": r"\b(freeze|freezing|frozen)\b",
    "course_prerequisite": r"\bpre[ -]?req(uisite)?s?\b",
    "cgpa": r"\b(cgpa|gpa)\b",
}


def classify_topic(text):
    text = (text or "").strip()
    if not text or re.fullmatch(r"(\[no speech detected\]|thanks?|thank you|ok(ay)?|shukriya)[!. ]*", text, re.I):
        return "excluded"
    intent = classify_intent_node({"query": text})["intent"]
    if intent in ("greeting", "irrelevant"):
        return "excluded"
    if intent == "identity":
        return "student_details"
    if intent in TOPICS:
        return intent
    if contains_urdu_script(text):
        text = transliterate_urdu_to_roman(text)
    for topic, pattern in EXTRA_PATTERNS.items():
        if re.search(pattern, text, re.I):
            return topic
    return "other"


def prepare_topics(db_conn):
    """Add missing columns and label older messages. Safe to run again."""
    with db_conn.cursor() as cur:
        cur.execute("""
            SELECT COUNT(*) AS columns_found FROM information_schema.columns
            WHERE table_schema = current_schema() AND table_name = 'chat_message'
              AND column_name IN ('topic', 'discovered_topic', 'is_suggestive')
        """)
        if cur.fetchone()["columns_found"] < 3:
            cur.execute("""
                ALTER TABLE Chat_Message
                    ADD COLUMN IF NOT EXISTS topic TEXT,
                    ADD COLUMN IF NOT EXISTS discovered_topic TEXT,
                    ADD COLUMN IF NOT EXISTS is_suggestive BOOLEAN
            """)
    db_conn.commit()  # Release the schema lock before classifying history.

    with db_conn.cursor() as cur:
        cur.execute("""
            SELECT message_id, message_text FROM Chat_Message
            WHERE sender = 'User' AND topic IS NULL
        """)
        updates = [(classify_topic(row["message_text"]), row["message_id"]) for row in cur.fetchall()]
        cur.executemany("""
            UPDATE Chat_Message SET topic = %s
            WHERE message_id = %s AND topic IS NULL AND sender = 'User'
        """, updates)
    db_conn.commit()
    return len(updates)


def _student_details(cur):
    # A question can mention another student as well as its author.
    cur.execute("SELECT s.sid, u.name FROM Student s LEFT JOIN Users u ON u.user_id = s.user_id")
    names, student_ids = set(), set()
    for student in cur.fetchall():
        student_ids.add(student["sid"].casefold())
        name = unicodedata.normalize("NFKC", student["name"] or "")
        names.update(re.findall(r"[^\W\d_]+", name.casefold()))
    return names, student_ids


def _mask_details(text, names, student_ids):
    """Remove registered names, IDs and common contact details from free text."""
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"https?://\S+|\S+@\S+|@\w+", "[hidden]", text, flags=re.I)
    text = re.sub(r"\b(?:\d{2,4}[\s_/-]*)?arid[\s_/-]*\d+\b", "[hidden]", text, flags=re.I)
    text = re.sub(r"\b(?:student id|roll|registration)\s*(?:number|no\.?)?\s*(?:is|:|#)?\s*\d+\b",
                  "[hidden]", text, flags=re.I)
    text = re.sub(r"\+?\d(?:[ ()-]*\d){6,}", "[hidden]", text)

    def hide_id(match):
        return "[hidden]" if match[0].casefold() in student_ids else match[0]

    def hide_name(match):
        return "[hidden]" if match[0].casefold() in names else match[0]

    text = re.sub(r"\b[\w/-]+\b", hide_id, text)
    text = re.sub(r"[^\W\d_]+", hide_name, text)
    return re.sub(r"\[hidden\](?:\s+\[hidden\])+", "[hidden]", text).strip()


def get_suggestive_questions(teacher_id, days, end_date, db_conn, scope="advisees"):
    end = end_date or date.today()
    start = end - timedelta(days=days - 1)
    with db_conn.cursor() as cur:
        cur.execute("""
            SELECT cm.message_text, cm.topic, cm.discovered_topic, s.sid AS student_id
            FROM Chat_Message cm
            JOIN Chat_Session sess ON sess.session_id = cm.session_id
            JOIN Student s ON s.sid = sess.student_id
            LEFT JOIN Class_Section cs ON cs.section_id = s.section_id
            WHERE (%s = 'overall' OR cs.advisor_id = %s)
              AND cm.sender = 'User' AND cm.topic <> 'excluded'
              AND cm.is_suggestive IS TRUE AND cm.timestamp >= %s AND cm.timestamp < %s
            ORDER BY cm.timestamp DESC, cm.message_id DESC
        """, (scope, teacher_id, start, end + timedelta(days=1)))
        questions = cur.fetchall()
        if not questions:
            return []

        names, student_ids = _student_details(cur)

    results = []
    for row in questions:
        topic = TOPICS.get(row["topic"], "Other")
        if row["topic"] == "other" and row["discovered_topic"]:
            topic = _mask_details(row["discovered_topic"], names, student_ids)
        question = {
            "topic": topic,
            "text": _mask_details(row["message_text"] or "", names, student_ids),
        }
        if scope == "advisees":
            question["student_id"] = row["student_id"]
        results.append(question)
    return results


def get_query_trends(teacher_id, days, end_date, db_conn, scope="advisees"):
    if scope == "overall":
        teacher_id = None
    end = end_date or date.today()
    start = end - timedelta(days=days - 1)
    previous_start = start - timedelta(days=days)
    with db_conn.cursor() as cur:
        cur.execute("""
            SELECT cm.timestamp::date AS day, sess.student_id, cm.topic, cm.discovered_topic,
                   cm.is_suggestive,
                   UPPER(COALESCE(cm.emotion, '')) LIKE '%%STRESS%%' AS stressed
            FROM Chat_Message cm
            JOIN Chat_Session sess ON sess.session_id = cm.session_id
            JOIN Student s ON s.sid = sess.student_id
            LEFT JOIN Class_Section cs ON cs.section_id = s.section_id
            WHERE (%s = 'overall' OR cs.advisor_id = %s)
              AND cm.sender = 'User' AND cm.topic <> 'excluded'
              AND cm.timestamp >= %s AND cm.timestamp < %s
        """, (scope, teacher_id, previous_start, end + timedelta(days=1)))
        rows = cur.fetchall()
        if any(row["discovered_topic"] for row in rows):
            names, student_ids = _student_details(cur)
            for row in rows:
                if row["discovered_topic"]:
                    row["discovered_topic"] = _mask_details(row["discovered_topic"], names, student_ids)

    groups = defaultdict(list)
    students = set()
    for row in rows:
        discovered = row["discovered_topic"] if row["topic"] == "other" else None
        groups[(row["topic"], discovered)].append(row)
        if row["day"] >= start:
            students.add(row["student_id"])

    topics = []
    for (topic, discovered), messages in groups.items():
        current = [m for m in messages if m["day"] >= start]
        count = len(current)
        previous = len(messages) - count
        daily = [0] * days
        for message in current:
            daily[(message["day"] - start).days] += 1
        topics.append({
            "topic": discovered or TOPICS.get(topic, "Other"),
            "source": "discovered" if discovered else ("other" if topic == "other" else "known"),
            "questions": count,
            "unique_students": len({m["student_id"] for m in current}),
            "stress_questions": sum(m["stressed"] for m in current),
            "suggestive_questions": sum(m["is_suggestive"] is True for m in current),
            "informational_questions": sum(m["is_suggestive"] is False for m in current),
            "pending_questions": sum(m["is_suggestive"] is None for m in current),
            "previous_questions": previous,
            "change_percent": round((count - previous) * 100 / previous, 1) if previous else None,
            "daily_counts": daily,
        })

    topics.sort(key=lambda item: (-item["questions"], item["topic"]))
    return {
        "scope": scope,
        "teacher_id": teacher_id,
        "start_date": start,
        "end_date": end,
        "previous_start_date": previous_start,
        "previous_end_date": start - timedelta(days=1),
        "total_questions": sum(t["questions"] for t in topics),
        "suggestive_questions": sum(t["suggestive_questions"] for t in topics),
        "informational_questions": sum(t["informational_questions"] for t in topics),
        "pending_questions": sum(t["pending_questions"] for t in topics),
        "unique_students": len(students),
        "dates": [start + timedelta(days=i) for i in range(days)],
        "topics": topics,
    }
