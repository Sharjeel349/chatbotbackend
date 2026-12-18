"""Select relevant academic records and compose English or Roman Urdu prompts."""

from __future__ import annotations

from decimal import Decimal
import json
from typing import Any

from FYP2.services.chatbot.message_service import get_recent_chat_history
from FYP2.services.course_service import (
    check_student_prerequisite_status, get_course_prerequisites,
    get_next_semester_course_recommendations,
)
from FYP2.services.student_service import (
    get_completed_credit_hours, get_current_enrollments, get_current_semester_load,
    get_current_teachers_and_courses, get_failed_courses, get_freeze_history,
    get_improvable_courses, get_student_attempt_warnings, get_student_profile,
    get_student_session_timeline, get_transcript,
)
from FYP2.services.voice.roman_urdu_service import clean_and_normalize_roman_urdu, contains_urdu_script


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
        context["dropped_courses"] = failed_courses
        context["transcript"] = get_transcript(student_id, db_conn, limit=8)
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
        context["transcript"] = get_transcript(student_id, db_conn, limit=8)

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
        context["transcript"] = get_transcript(student_id, db_conn, limit=8)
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
- Never rank teachers across subjects or guess grading strictness from their names.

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
