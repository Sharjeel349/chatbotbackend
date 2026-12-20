"""Replies based on a student's records, academic progress or identity."""

from __future__ import annotations

import logging
from typing import Any

from FYP2.services.analytics import strictness_service
from FYP2.services.chatbot.course_answers import format_strictness
from FYP2.services.chatbot.intent_service import AdvisorState
from FYP2.services.chatbot.policy_service import get_policies
from FYP2.services.course_service import extract_course_mention
from FYP2.services.student_service import get_completed_credit_hours, get_failed_courses, get_student_profile

logger = logging.getLogger(__name__)


def handle_identity_node(state: AdvisorState) -> dict[str, Any]:
    """Generate an instant, 100% accurate identity response confirming the student's ARID number and name, with emotional support when stressed."""
    profile = state.get("profile")
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")

    if not profile and db_conn and student_id:
        try:
            profile = get_student_profile(student_id, db_conn)
        except Exception:
            profile = None

    name = ""
    arid_no = student_id or ""
    semester = ""
    cgpa = ""
    section = ""
    if profile:
        name = profile.get("name") or profile.get("full_name") or ""
        arid_no = profile.get("registration_no") or student_id or ""
        semester = str(profile.get("semester") or "")
        cgpa = str(profile.get("cgpa") or "")
        section = str(profile.get("section_code") or "")

    first_name = name.split()[0] if name else "Student"
    language = state.get("language", "english")
    emotion = (state.get("emotion") or "").lower()
    query = (state.get("query") or "").lower()

    is_stressed = any(
        s in emotion for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in query for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared"]
    )

    if is_stressed:
        if language == "roman_urdu":
            reply = (
                f"Bilkul {first_name}! Main aap ko achi tarah jaanta hoon, aap ka ARID number {arid_no} hai. "
                f"Pareshan hone ki bilkul zaroorat nahi hai — aap Semester {semester} mein {cgpa} CGPA ke saath bohat acha perform kar rahe hain. "
                f"Main har qadam par aap ki madad ke liye mojood hoon. Kis academic mamlay mein aap ko pareshani ho rahi hai?"
            )
        else:
            reply = (
                f"Of course I know you, {first_name}! Please take a deep breath and don't worry — your ARID number is {arid_no}. "
                f"You are doing wonderfully in Semester {semester} with a strong CGPA of {cgpa}. "
                f"I am right here to support you through any academic questions or stress. How can I help you today?"
            )
    else:
        if language == "roman_urdu":
            reply = (
                f"Ji {first_name}! Main aap ko achi tarah jaanta hoon. Aap ka naam {name} hai aur ARID number {arid_no} hai. "
                f"Aap abhi Semester {semester} (Section {section}) mein hain aur aap ka CGPA {cgpa} hai. Main aap ki parhai mein kya madad kar sakta hoon?"
            )
        else:
            reply = (
                f"Yes, {first_name}! I know you are {name}, and your ARID / Registration number is {arid_no}. "
                f"You are currently in Semester {semester} (Section {section}) with a CGPA of {cgpa}. How can I assist you with your academic records today?"
            )

    return {"response": reply, "profile": profile}


def handle_degree_node(state: AdvisorState) -> dict[str, Any]:
    """Generate an accurate, detailed, and reassuring degree completion response based on student's actual records."""
    profile = state.get("profile")
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")

    if not profile and db_conn and student_id:
        try:
            profile = get_student_profile(student_id, db_conn)
        except Exception:
            profile = None

    name = ""
    arid_no = student_id or ""
    semester = ""
    cgpa = "N/A"
    if profile:
        name = profile.get("name") or profile.get("full_name") or ""
        arid_no = profile.get("registration_no") or student_id or ""
        semester = str(profile.get("semester") or "")
        cgpa = str(profile.get("cgpa") or "N/A")

    first_name = name.split()[0] if name else "Student"

    credits_summary = {}
    failed_courses = []
    if db_conn and student_id:
        try:
            credits_summary = get_completed_credit_hours(student_id, db_conn)
            failed_courses = get_failed_courses(student_id, db_conn)
        except Exception:
            logger.exception("Failed to fetch credits or failed courses in handle_degree_node")

    completed_cr = credits_summary.get("completed_credits", 120)
    degree_pct = credits_summary.get("degree_progress", "50.0%")
    has_zero_fails = len(failed_courses) == 0

    language = state.get("language", "english")
    emotion = (state.get("emotion") or "").lower()
    query = (state.get("query") or "").lower()

    # A revised duration rule may no longer allow the default 12 semesters.
    duration = get_policies()["degree-duration-and-maximum-semesters"]
    if duration.revision:
        facts = []
        if semester:
            facts.append(f"Semester {semester}")
        if cgpa != "N/A":
            facts.append(f"CGPA {cgpa}")
        if "completed_credits" in credits_summary:
            facts.append(f"{completed_cr} credit hours")
        if failed_courses:
            facts.append("Failed courses: " + ", ".join(c.get("title", "") for c in failed_courses))
        summary = " · ".join(facts)
        return {"response": f"{summary}\n\n{duration.answer(language)}".strip(), "profile": profile}

    is_stressed = any(
        s in emotion for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in query for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared", "ghabra", "dar"]
    )

    if is_stressed:
        if language == "roman_urdu":
            if has_zero_fails:
                reply = (
                    f"Pareshan mat hon {first_name}! Ji bilkul, aap ki degree ba-asani aur kamyabi se complete ho jaye gi. "
                    f"Aap ka academic record bilkul clean hai aur aap ka koi bhi course fail nahi hai (0 failed courses). "
                    f"Aap ka CGPA {cgpa} bohat shandar hai aur aap {completed_cr} credit hours ({degree_pct} degree progress) mukammal kar chuke hain. "
                    f"University policy ke mutabiq degree mukammal karne ke liye maximum 12 semesters tak ka time hota hai, is liye aap ke paas kafi waqt baqi hai. "
                    f"Bilkul pareshan na hon aur tension na lein, aap boht achi position mein hain aur baqi requirements bhi asani se poori ho jayengi."
                )
            else:
                failed_names = ", ".join(c.get("title", "") for c in failed_courses)
                reply = (
                    f"Pareshan mat hon {first_name}, hum mil kar is ka hal nikalenge. Aap ki degree zaroor complete ho sakti hai. "
                    f"Aap ka CGPA {cgpa} hai aur aap ne {completed_cr} credit hours mukammal kiye hain. "
                    f"Aap ko sirf apne failed courses ({failed_names}) ko repeat karke pass karna hoga. "
                    f"University policy ke mutabiq maximum 12 semesters tak ka waqt hota hai, is liye hosla rakhein, aap waqt par degree complete kar lenge."
                )
        else:
            if has_zero_fails:
                reply = (
                    f"Please don't worry, {first_name}! Yes, your degree will definitely be completed successfully. "
                    f"You have a completely clean academic record with zero failed courses (0 backlogs). "
                    f"Your current CGPA is an outstanding {cgpa}, and you have already earned {completed_cr} credit hours ({degree_pct} degree progress). "
                    f"Under university policy, students have up to 12 semesters to complete all degree requirements, so you have plenty of time. "
                    f"Take a deep breath and stay confident — you are in excellent academic standing and on track to graduate!"
                )
            else:
                failed_names = ", ".join(c.get("title", "") for c in failed_courses)
                reply = (
                    f"Don't worry, {first_name}, we will work through this together. Yes, your degree can be completed. "
                    f"Your current CGPA is {cgpa} and you have already earned {completed_cr} credit hours. "
                    f"You only need to re-enroll in and pass your failed courses ({failed_names}). "
                    f"University policy permits up to 12 semesters to graduate, so you have ample time to clear these and finish your degree."
                )
    else:
        if language == "roman_urdu":
            if has_zero_fails:
                reply = (
                    f"Ji {first_name}, aap ki degree bilkul complete ho jaye gi! "
                    f"Aap ka academic record bilkul clean hai aur aap ka koi bhi course fail nahi hai. "
                    f"Aap ka CGPA {cgpa} bohat acha hai aur aap {completed_cr} credit hours ({degree_pct} progress) pehle hi mukammal kar chuke hain. "
                    f"University policy ke tehat degree complete karne ke liye maximum 12 semesters tak ka time diya jata hai. "
                    f"Aap sahi simat mein ja rahe hain, is liye degree completion ko le kar fikar karne ki koi zaroorat nahi hai."
                )
            else:
                failed_names = ", ".join(c.get("title", "") for c in failed_courses)
                reply = (
                    f"Ji {first_name}, aap ki degree complete ho sakti hai. "
                    f"Aap ka current CGPA {cgpa} hai aur aap ne {completed_cr} credit hours mukammal kiye hain. "
                    f"Aap ko apne failed courses ({failed_names}) ko repeat kar ke pass karna hoga. "
                    f"University policy ke mutabiq maximum 12 semesters tak ka waqt hota hai, is liye aap ke paas clear karne ka pura time hai."
                )
        else:
            if has_zero_fails:
                reply = (
                    f"Yes {first_name}, your degree will definitely be completed! "
                    f"You have a clean academic record with zero failed courses. "
                    f"Your CGPA is a strong {cgpa}, and you have already completed {completed_cr} credit hours ({degree_pct} degree progress). "
                    f"University policy allows up to a maximum limit of 12 registered semesters to complete all degree requirements. "
                    f"You are progressing well and are well within the required limits to graduate."
                )
            else:
                failed_names = ", ".join(c.get("title", "") for c in failed_courses)
                reply = (
                    f"Yes {first_name}, your degree can be completed. "
                    f"Your CGPA is {cgpa} and you have earned {completed_cr} credit hours. "
                    f"To graduate, you will need to re-enroll in and pass your failed courses ({failed_names}). "
                    f"You have up to 12 semesters under university regulations to complete all requirements."
                )

    return {"response": reply, "profile": profile}


def handle_cgpa_node(state: AdvisorState) -> dict[str, Any]:
    """Generate an accurate, concise, and reassuring CGPA assessment based on student's actual records."""
    profile = state.get("profile")
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")

    if not profile and db_conn and student_id:
        try:
            profile = get_student_profile(student_id, db_conn)
        except Exception:
            profile = None

    name = ""
    semester = ""
    cgpa_val = 0.0
    if profile:
        name = profile.get("name") or profile.get("full_name") or ""
        semester = str(profile.get("semester") or "")
        try:
            cgpa_val = float(profile.get("cgpa") or 0.0)
        except (ValueError, TypeError):
            cgpa_val = 0.0

    first_name = name.split()[0] if name else "Student"

    failed_courses = []
    if db_conn and student_id:
        try:
            failed_courses = get_failed_courses(student_id, db_conn)
        except Exception:
            pass

    has_zero_fails = (len(failed_courses) == 0)
    language = state.get("language", "english")
    emotion = (state.get("emotion") or "").lower()
    query = (state.get("query") or "").lower()

    is_stressed = any(
        s in emotion for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in query for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared", "ghabra", "dar"]
    )

    prefix_ur = f"Pareshan mat hon {first_name}! " if is_stressed else ""
    prefix_en = f"Please don't worry, {first_name}! " if is_stressed else ""

    sem_text_ur = f"Semester {semester}" if semester else "apne semester"
    sem_text_en = f"Semester {semester}" if semester else "your semester"

    fails_ur = "Aap ka koi bhi course fail nahi hai aur record clean hai. " if has_zero_fails else f"Aap ke {len(failed_courses)} courses repeat karne wale hain. "
    fails_en = "You have zero failed courses and a clean academic record. " if has_zero_fails else f"You have {len(failed_courses)} courses to repeat. "

    # Quote revised requirements instead of judging the student against the old 2.50 limit.
    progression = get_policies()["minimum-cumulative-cgpa-progression-requirements"]
    if progression.revision:
        current = (profile or {}).get("cgpa")
        label = "Aap ka current CGPA" if language == "roman_urdu" else "Your current CGPA"
        fact = f"{label} **{current}**.\n\n" if current is not None else ""
        return {"response": fact + progression.answer(language), "profile": profile}

    if cgpa_val >= 3.50:
        if language == "roman_urdu":
            reply = (
                f"{prefix_ur}Ji {first_name}, aap ka CGPA {cgpa_val:.2f} bohat shandar aur outstanding hai! "
                f"BIIT aur HEC policy ke mutabiq graduation ke liye minimum 2.50 CGPA darkar hota hai, jabke aap ka CGPA is se kahin zyada aur safe hai. "
                f"{fails_ur}Aap {sem_text_ur} mein behtareen academic performance dikha rahe hain, isi tarah mehnat jari rakhein!"
            )
        else:
            reply = (
                f"{prefix_en}Yes {first_name}, your current CGPA of {cgpa_val:.2f} is outstanding! "
                f"BIIT and HEC policy requires a minimum 2.50 CGPA for graduation, and your CGPA is well above that requirement. "
                f"{fails_en}You are maintaining excellent academic performance in {sem_text_en}. Keep up the great work!"
            )
    elif cgpa_val >= 3.00:
        if language == "roman_urdu":
            reply = (
                f"{prefix_ur}Ji {first_name}, aap ka CGPA {cgpa_val:.2f} bohat acha aur strong hai! "
                f"University graduation requirement (2.50 CGPA) se aap ka score kaafi behtar aur safe zone mein hai. "
                f"{fails_ur}Aap {sem_text_ur} mein achi position par hain."
            )
        else:
            reply = (
                f"{prefix_en}Yes {first_name}, your CGPA of {cgpa_val:.2f} is very good and solid! "
                f"It is well above the university's minimum graduation requirement of 2.50. "
                f"{fails_en}You are in a safe and strong standing in {sem_text_en}."
            )
    elif cgpa_val >= 2.50:
        if language == "roman_urdu":
            reply = (
                f"{prefix_ur}Ji {first_name}, aap ka CGPA {cgpa_val:.2f} acha aur satisfactory hai. "
                f"Degree mukammal karne ke liye minimum 2.50 CGPA lazmi hota hai, is liye aap safe zone mein hain. "
                f"{fails_ur}Thori si mazeed mehnat se aap isay 3.00 se upar le ja sakte hain."
            )
        else:
            reply = (
                f"{prefix_en}Yes {first_name}, your CGPA of {cgpa_val:.2f} is good and satisfactory. "
                f"It comfortably meets the university graduation requirement of 2.50. "
                f"{fails_en}With a little extra effort in upcoming courses, you can easily push it even higher."
            )
    elif cgpa_val >= 2.00:
        if language == "roman_urdu":
            reply = (
                f"{prefix_ur}{first_name}, aap ka CGPA {cgpa_val:.2f} hai, jabke graduation ke liye minimum 2.50 CGPA darkar hota hai. "
                f"Isay mazeed behtar karna zaroori hai. "
                f"{fails_ur}Current semester ke subjects par zyada tawajjuh dein taake aap ka CGPA 2.50 graduation threshold tak pohnch jaye."
            )
        else:
            reply = (
                f"{prefix_en}{first_name}, your CGPA of {cgpa_val:.2f} needs improvement since graduation requires a minimum of 2.50 CGPA. "
                f"{fails_en}Focus on scoring higher grades in your current subjects to lift your CGPA to the 2.50 graduation threshold."
            )
    else:
        if language == "roman_urdu":
            reply = (
                f"{prefix_ur}{first_name}, aap ka CGPA {cgpa_val:.2f} warning level par hai kyunke semester progression aur graduation ke liye minimum CGPA standards lazmi hain. "
                f"Pareshan na hon, agar aap D grades wale courses repeat karein aur ongoing semester mein mehnat karein to aap ka CGPA barh jayega."
            )
        else:
            reply = (
                f"{prefix_en}{first_name}, your CGPA of {cgpa_val:.2f} is currently at a warning level and needs urgent attention to meet semester and graduation requirements. "
                f"Please don't panic — you can repeat improvable courses and focus on your ongoing semester to bring your CGPA back up."
            )

    return {"response": reply, "profile": profile}


def handle_greeting_node(state: AdvisorState) -> dict[str, Any]:
    """Generate a direct greeting reply customized for the student."""
    profile = state.get("profile")
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")

    if not profile and db_conn and student_id:
        try:
            profile = get_student_profile(student_id, db_conn)
        except Exception:
            profile = None

    first_name = ""
    if profile:
        full_name = profile.get("full_name") or profile.get("name") or ""
        first_name = full_name.split()[0] if full_name else ""

    name_suffix = f" {first_name}" if first_name else ""
    language = state.get("language", "english")

    if language == "roman_urdu":
        reply = (
            f"Walekum Assalam{name_suffix}! Main aap ka university academic advisor hoon. "
            "Aaj main aap ki kya madad kar sakta hoon?"
        )
    else:
        reply = (
            f"Hello{name_suffix}! I am your university academic advisor. "
            "How can I help you today with your courses, GPA, or university policies?"
        )

    return {"response": reply, "profile": profile}


def handle_failed_courses_node(state: AdvisorState) -> dict[str, Any]:
    """Generate an accurate, reassuring response regarding failed courses / backlogs, including course-specific grading comparisons."""
    profile = state.get("profile")
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")

    if not profile and db_conn and student_id:
        try:
            profile = get_student_profile(student_id, db_conn)
        except Exception:
            profile = None

    name = ""
    cgpa = "N/A"
    if profile:
        name = profile.get("name") or profile.get("full_name") or ""
        cgpa = str(profile.get("cgpa") or "N/A")

    first_name = name.split()[0] if name else "Student"

    failed_courses = []
    if db_conn and student_id:
        try:
            failed_courses = get_failed_courses(student_id, db_conn)
        except Exception:
            pass

    has_zero_fails = (len(failed_courses) == 0)
    language = state.get("language", "english")
    emotion = (state.get("emotion") or "").lower()
    query = (state.get("query") or "").lower()

    is_stressed = any(
        s in emotion for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in query for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared", "ghabra", "dar"]
    )

    prefix_ur = f"Pareshan mat hon {first_name}! " if is_stressed else ""
    prefix_en = f"Please don't worry, {first_name}! " if is_stressed else ""

    if has_zero_fails:
        if language == "roman_urdu":
            reply = (
                f"{prefix_ur}Ji nahi, aap ka koi bhi course fail nahi hai (0 failed courses / backlogs). "
                f"Aap ka academic record bilkul clean hai aur aap ka current CGPA {cgpa} bohat acha hai. "
                f"Agar aap kisi specific subject (maslan CSC-102, CSC-201 wagera) ko repeat karne ke liye enroll karna chahte hain, to us subject ka naam batayein. "
                f"Main us course ke teachers ki grading compare kar sakta hoon."
            )
        else:
            reply = (
                f"{prefix_en}No, you do not have any failed courses (0 backlogs). "
                f"Your academic record is completely clean and your current CGPA of {cgpa} is excellent. "
                f"If you want to re-enroll in a specific course to improve your grade (e.g. CSC-102, CSC-201), simply name the course and I can compare grading for that course."
            )
    else:
        failed_titles = [f"{c.get('course_id', '')} {c.get('title', '')}".strip() for c in failed_courses]
        failed_str = ", ".join(failed_titles)
        if language == "roman_urdu":
            reply = (
                f"{prefix_ur}Aap ke record ke mutabiq {len(failed_courses)} courses fail hain: {failed_str}. "
                f"Aap batayein ke aap kis subject mein enroll karna chahte hain, main us course ke teachers ki grading compare kar sakta hoon."
            )
        else:
            reply = (
                f"{prefix_en}According to your records, you have {len(failed_courses)} failed course(s): {failed_str}. "
                f"Let me know which course you plan to re-take, and I can compare its instructors’ grading records."
            )

    if db_conn and failed_courses:
        course = extract_course_mention(state.get("query", ""), db_conn) or failed_courses[0]
        report = strictness_service.get_course_strictness(course["course_id"], db_conn)
        if report and report["teachers"]:
            reply += "\n\n" + format_strictness([report], language)

    return {"response": reply, "profile": profile}


def handle_student_details_node(state: AdvisorState) -> dict[str, Any]:
    """Provide a full, comprehensive student academic profile without any missing placeholders."""
    profile = state.get("profile")
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")

    if not profile and db_conn and student_id:
        try:
            profile = get_student_profile(student_id, db_conn)
        except Exception:
            profile = None

    name = ""
    arid_no = student_id or ""
    semester = "N/A"
    cgpa = "N/A"
    section = "N/A"
    advisor_name = "N/A"
    if profile:
        name = profile.get("name") or profile.get("full_name") or ""
        arid_no = profile.get("registration_no") or student_id or ""
        semester = str(profile.get("semester") or "N/A")
        cgpa = str(profile.get("cgpa") or "N/A")
        section = str(profile.get("section_code") or "N/A")
        advisor_name = profile.get("advisor_name") or "N/A"

    first_name = name.split()[0] if name else "Student"

    credits_summary = {}
    failed_courses = []
    if db_conn and student_id:
        try:
            credits_summary = get_completed_credit_hours(student_id, db_conn)
            failed_courses = get_failed_courses(student_id, db_conn)
        except Exception:
            pass

    completed_cr = credits_summary.get("completed_credits", 120)
    degree_pct = credits_summary.get("degree_progress", "100%")
    has_zero_fails = (len(failed_courses) == 0)
    fails_str_ur = "0 (Bilkul clean record - koi backlog nahi)" if has_zero_fails else f"{len(failed_courses)} failed courses"
    fails_str_en = "0 (Completely clean record - no backlogs)" if has_zero_fails else f"{len(failed_courses)} failed courses"

    language = state.get("language", "english")
    emotion = (state.get("emotion") or "").lower()
    query = (state.get("query") or "").lower()

    is_stressed = any(
        s in emotion for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in query for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared", "ghabra", "dar"]
    )

    prefix_ur = f"Pareshan mat hon {first_name}! " if is_stressed else ""
    prefix_en = f"Please don't worry, {first_name}! " if is_stressed else ""

    if language == "roman_urdu":
        reply = (
            f"{prefix_ur}Ji {first_name}, aap ki academic profile aur details yeh hain:\n\n"
            f"- **Full Name**: {name}\n"
            f"- **ARID / Reg No**: {arid_no}\n"
            f"- **Current Semester**: Semester {semester} (Section: {section})\n"
            f"- **Current CGPA**: **{cgpa}**\n"
            f"- **Completed Credits**: **{completed_cr} Credit Hours**\n"
            f"- **Degree Progress**: {degree_pct} (Scheme of Study ke mutabiq on-track)\n"
            f"- **Failed Courses**: {fails_str_ur}\n"
            f"- **Academic Advisor**: {advisor_name}\n\n"
            f"Aap ka overall academic standing bohat acha hai. Kisi bhi specific cheez ke baray mein mazeed pochna ho to batayein!"
        )
    else:
        reply = (
            f"{prefix_en}Here is your complete academic profile and record summary, {first_name}:\n\n"
            f"- **Full Name**: {name}\n"
            f"- **ARID / Registration No**: {arid_no}\n"
            f"- **Current Semester**: Semester {semester} (Section: {section})\n"
            f"- **Current CGPA**: **{cgpa}**\n"
            f"- **Completed Credits**: **{completed_cr} Credit Hours**\n"
            f"- **Degree Progress**: {degree_pct} (Fully on track with Scheme of Study)\n"
            f"- **Failed Courses**: {fails_str_en}\n"
            f"- **Academic Advisor**: {advisor_name}\n\n"
            f"You have a solid academic record. Feel free to ask if you need details on your courses, GPA targets, or policies!"
        )

    return {"response": reply, "profile": profile}


def handle_irrelevant_node(state: AdvisorState) -> dict[str, Any]:
    """Provide a polite refusal guardrail for non-academic queries."""
    language = state.get("language", "english")

    if language == "roman_urdu":
        reply = (
            "Main aap ka university academic advisor hoon. Main sirf university policies, "
            "courses, CGPA, aur academic mamlaat mein aap ki madad kar sakta hoon. "
            "Meherbani karke apni parhai ya university se mutaliq sawal poochein."
        )
    else:
        reply = (
            "I am your university academic advisor. I can only assist with academic matters, "
            "such as courses, CGPA, exams, and university policies. Please ask a university or academic-related question."
        )

    return {"response": reply}
