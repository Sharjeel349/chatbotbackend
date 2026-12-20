"""Replies about semester policies, course prerequisites and grading."""

from __future__ import annotations

import re
from typing import Any

from FYP2.services.analytics import strictness_service
from FYP2.services.chatbot.intent_service import AdvisorState
from FYP2.services.chatbot.policy_service import get_policies
from FYP2.services.course_service import extract_course_mention, get_course_prerequisite_details
from FYP2.services.student_service import get_student_profile


def _policy_text(state: AdvisorState, *ids: str) -> str:
    policies = get_policies()
    language = state.get("language", "english")
    return "\n\n".join(policies[key].answer(language) for key in ids)


def handle_policy_node(state: AdvisorState) -> dict[str, Any]:
    """Quote the published wording so percentages and deadlines stay exact."""
    reply = _policy_text(state, *state["policy_ids"])
    return {"response": reply, "knowledge": reply}


def handle_cgpa_policy_node(state: AdvisorState) -> dict[str, Any]:
    """Keep the student's actual CGPA separate from the published rules."""
    profile = state.get("profile")
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")

    if not profile and db_conn and student_id:
        try:
            profile = get_student_profile(student_id, db_conn)
        except Exception:
            profile = None

    reply = _policy_text(state, "degree-duration-and-maximum-semesters",
                         "minimum-cumulative-cgpa-progression-requirements")
    if profile and profile.get("cgpa") is not None:
        label = "Aap ka current CGPA" if state.get("language") == "roman_urdu" else "Your current CGPA"
        reply += f"\n\n{label} **{profile['cgpa']}**."
    return {"response": reply, "profile": profile}


def _semester_policy(state: AdvisorState, key: str) -> dict[str, Any]:
    text = _policy_text(state, key)
    emotion = (state.get("emotion") or "").lower()
    query_lower = (state.get("query") or "").lower()
    is_stressed = any(
        s in emotion for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in query_lower for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared"]
    )

    prefix = ""
    if is_stressed:
        prefix = "Pareshan mat hon! " if state.get("language") == "roman_urdu" else "Please don't worry! "
    return {"response": prefix + text, "knowledge": text}


def handle_course_drop_policy_node(state: AdvisorState) -> dict[str, Any]:
    return _semester_policy(state, "course-drop-and-course-withdrawal-policy")


def handle_semester_freeze_policy_node(state: AdvisorState) -> dict[str, Any]:
    return _semester_policy(state, "semester-freeze-policy")


def format_strictness(reports, language):
    urdu = language == "roman_urdu"
    lines = []
    if any(t["difference_pp"] is not None for course in reports for t in course["teachers"]):
        lines.append(
            "Strictness ke liye isi subject mein milte julte pehle ke GPA walay students ke D/F rates compare kiye hain."
            if urdu else
            "Strictness compares D/F rates for students with similar prior GPAs in the same subject."
        )
    for course in reports:
        lines.append(f"**{course['course_id']} — {course['title']}**")
        for teacher in course["teachers"]:
            sections = ", ".join(teacher["sections"])
            line = f"- {teacher['teacher_name']} ({sections})"
            total = teacher["total_graded"]
            if not total:
                message = "Abhi tak koi grade record nahi hua." if urdu else "No completed grades yet."
                lines.append(f"{line} — {message}")
                continue

            if teacher["difference_pp"] is not None:
                level = teacher["strictness_level"]
                if urdu:
                    level = {"Higher": "Zyada strict", "Typical": "Aam grading", "Lower": "Kam strict"}[level]
                matched_label = "Milte julte GPA walay students" if urdu else "Matched students"
                peer_label = "baqi teachers" if urdu else "other teachers"
                line += (f" — {level} ({matched_label} D/F {teacher['observed_df_rate']:g}%, "
                         f"{peer_label} {teacher['expected_df_rate']:g}%)")

            unit = "grade" if total == 1 else "grades"
            history = f"Kul {total} {unit}" if urdu else f"{total} completed {unit}"
            rates = ", ".join(f"{grade.upper()} {teacher[grade + '_rate']:g}%" for grade in "abcdf")
            lines.append(f"{line} — {history} · D/F {teacher['df_rate']:g}%\n  {rates}")
    return "\n".join(lines)


def handle_teacher_strictness_node(state: AdvisorState) -> dict[str, Any]:
    """Show a named course or only the student's own teachers this term."""
    db = state.get("db_conn")
    language = state.get("language", "english")
    urdu = language == "roman_urdu"
    query = state.get("query", "")
    student_id = state.get("student_id")
    if not db:
        return {"response": "Teacher grading ka data abhi available nahi hai." if urdu
                else "Teacher grading data is currently unavailable."}

    course = extract_course_mention(query, db)
    if course:
        report = strictness_service.get_course_strictness(course["course_id"], db)
        if not report or not report["teachers"]:
            return {"response": (f"{course['course_id']} ke liye is semester koi teacher listed nahi hai."
                                 if urdu else f"No active teachers are listed for {course['course_id']}.")}
        reports = [report]
    elif re.search(r"\b[A-Za-z]{2,4}[\s-]*\d{3}\b", query):
        return {"response": "Course ID nahi mili. Dobara check karein." if urdu
                else "I couldn't find that course ID. Please check the code."}
    else:
        reports = strictness_service.get_current_strictness(student_id, db) if student_id else []
        if not reports:
            return {"response": "Aap ke current subjects nahi milay. Teacher grading ke liye course ID batayein."
                    if urdu else "I found no current enrolments. Enter a course ID to compare teacher grading."}

    reply = format_strictness(reports, language)
    if "stress" in (state.get("emotion") or "").lower():
        reply += ("\nYeh andaza hai. Aap ka apna result mukhtalif ho sakta hai." if urdu
                  else "\nThese past results don't determine your own grade.")
    if course and "enroll" in query.lower():
        reply += ("\nEnroll karne se pehle section ka timetable bhi check karein." if urdu
                  else "\nCheck the section timetable before enrolling.")
    return {"response": reply}


def handle_course_prerequisite_node(state: AdvisorState) -> dict[str, Any]:
    """Provide an instant, accurate answer for course prerequisites using the database."""
    query = (state.get("query") or "").strip()
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")
    language = state.get("language", "roman_urdu")

    course_info = extract_course_mention(query, db_conn) if db_conn else None

    if not course_info:
        if language == "roman_urdu":
            reply = (
                "BIIT / University policy ke mutabiq agar kisi course ka pre-requisite muqarrar ho, "
                "to jab tak student us pre-requisite subject ko kamyabi se pass nahi kar leta, "
                "wo agla advance course enroll nahi kar sakta.\n\n"
                "Agar aap kisi specific subject (maslan **MAP / MAD**, **CV**, **PDC**, **OOP**, **OS**, **Compiler** wagera) "
                "ka pre-requisite janna chahte hain, to course ka naam batayein!"
            )
        else:
            reply = (
                "According to university academic policy, a student cannot enroll in an advanced course "
                "until all its prerequisite courses have been successfully passed.\n\n"
                "If you would like to check prerequisites for a specific course (such as **MAD**, **CV**, **PDC**, **OOP**, etc.), "
                "please mention the course name or code!"
            )
        return {"response": reply}

    course_id = course_info["course_id"]
    course_title = course_info["title"]
    details = get_course_prerequisite_details(course_id, student_id, db_conn) if db_conn else {}
    prereqs = details.get("prerequisites", [])

    if not prereqs:
        if language == "roman_urdu":
            reply = (
                f"**{course_title} ({course_id})** ka official Scheme of Study ke mutabiq koi prerequisite course nahi hai.\n\n"
                f"Aap is course ko kisi bhi pehle subject ke baghair direct enroll kar sakte hain!"
            )
        else:
            reply = (
                f"**{course_title} ({course_id})** does not have any prerequisite course according to the Scheme of Study.\n\n"
                f"You can enroll in this course directly without any prior subject requirement!"
            )
        return {"response": reply}

    if language == "roman_urdu":
        lines = [f"**{course_title} ({course_id})** ke prerequisite courses yeh hain:\n"]
        all_passed = True
        for idx, pr in enumerate(prereqs, start=1):
            pid = pr["prerequisite_id"]
            ptitle = pr["prerequisite_title"]
            status = pr["status"]
            grade = pr.get("grade")
            if status == "Passed":
                status_str = f"Pass hai (Grade: **{grade}**)"
            elif status == "Failed":
                status_str = f"Fail hai (Grade: **F**)"
                all_passed = False
            else:
                status_str = f"Abhi tak enroll / pass nahi kiya"
                all_passed = False
            lines.append(f"{idx}. **{ptitle} ({pid})** — {status_str}")

        if all_passed:
            lines.append(
                f"\n**Eligibility Status**: Mubarak ho! Aap ne is course ke tamam prerequisites kamyabi se pass kar liye hain, "
                f"is liye aap **{course_title}** enroll karne ke liye fully **eligible** hain!"
            )
        else:
            lines.append(
                f"\n**Advising Note**: University policy ke mutabiq jab tak aap pehle yeh prerequisite course pass nahi karte, "
                f"tab tak aap **{course_title}** mein enroll nahi kar sakte. Baraye meherbani pehle prerequisite clear karein."
            )
        reply = "\n".join(lines)
    else:
        lines = [f"The prerequisites for **{course_title} ({course_id})** are:\n"]
        all_passed = True
        for idx, pr in enumerate(prereqs, start=1):
            pid = pr["prerequisite_id"]
            ptitle = pr["prerequisite_title"]
            status = pr["status"]
            grade = pr.get("grade")
            if status == "Passed":
                status_str = f"Passed (Grade: **{grade}**)"
            elif status == "Failed":
                status_str = f"Failed"
                all_passed = False
            else:
                status_str = f"Not Taken Yet"
                all_passed = False
            lines.append(f"{idx}. **{ptitle} ({pid})** — {status_str}")

        if all_passed:
            lines.append(
                f"\n**Eligibility Status**: Great news! You have already cleared all prerequisites, "
                f"so you are fully **eligible** to enroll in **{course_title}**!"
            )
        else:
            lines.append(
                f"\n**Advising Note**: Under university rules, you must successfully complete the prerequisite course(s) "
                f"before enrolling in **{course_title}**."
            )
        reply = "\n".join(lines)

    return {"response": reply}
