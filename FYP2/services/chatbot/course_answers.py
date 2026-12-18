"""Replies about semester policies, course prerequisites and grading."""

from __future__ import annotations

import re
from typing import Any

from FYP2.services.analytics import strictness_service
from FYP2.services.chatbot.intent_service import AdvisorState
from FYP2.services.chatbot.knowledge_service import get_knowledge_sections, retrieve_knowledge
from FYP2.services.course_service import extract_course_mention, get_course_prerequisite_details
from FYP2.services.student_service import get_student_profile


def handle_fee_policy_node(state: AdvisorState) -> dict[str, Any]:
    """Quote the requested policy so the model cannot mix up percentage ranges."""
    headings = tuple(state["fee_sections"])
    answers = []
    for section in get_knowledge_sections():
        if section.startswith(headings):
            english, _, roman = section.partition("\n### Roman Urdu\n")
            text = roman if state.get("language") == "roman_urdu" and roman else english
            answers.append(text.strip().removeprefix("## "))

    reply = "\n\n".join(answers)
    return {"response": reply, "knowledge": reply}


def handle_cgpa_policy_node(state: AdvisorState) -> dict[str, Any]:
    """Provide the official BIIT / HEC semester CGPA progression and degree duration policy."""
    profile = state.get("profile")
    db_conn = state.get("db_conn")
    student_id = state.get("student_id")

    if not profile and db_conn and student_id:
        try:
            profile = get_student_profile(student_id, db_conn)
        except Exception:
            profile = None

    semester = ""
    cgpa_val = None
    if profile:
        semester = str(profile.get("semester") or "")
        try:
            cgpa_val = float(profile.get("cgpa") or 0.0)
        except (ValueError, TypeError):
            cgpa_val = None

    language = state.get("language", "english")

    user_note_ur = ""
    user_note_en = ""
    if cgpa_val is not None:
        sem_str = f"Semester {semester}" if semester else "current semester"
        if cgpa_val >= 2.50:
            user_note_ur = f"\n\nAap ka current CGPA **{cgpa_val:.2f}** ({sem_str}) hai, jo ke graduation requirement (2.50) se ooper aur safe hai."
            user_note_en = f"\n\nYour current CGPA is **{cgpa_val:.2f}** ({sem_str}), which comfortably meets the 2.50 graduation requirement."
        else:
            user_note_ur = f"\n\nAap ka current CGPA **{cgpa_val:.2f}** hai. Graduation ke liye aap ko isay 2.50 tak lana hoga."
            user_note_en = f"\n\nYour current CGPA is **{cgpa_val:.2f}**. You will need to raise it to at least 2.50 for graduation."

    if language == "roman_urdu":
        reply = (
            "BIIT aur HEC undergraduate policy ke mutabiq CGPA aur degree duration ke qawaneen yeh hain:\n\n"
            "- **Degree Duration**: Standard undergraduate program **8 semesters** (4 saal) ka hota hai. "
            "Agar koi subject fail ho ya repeat karna paray, to degree mukammal karne ke liye maximum **12 registered semesters** tak ka waqt milta hai (12th semester ke baad drop rule lagta hai).\n"
            "- **Graduation Requirement**: Degree completion aur graduation ke liye minimum cumulative CGPA **2.50** lazmi hai.\n"
            "- **Har Semester Ki Minimum Cumulative CGPA Progression**:\n"
            "  - **Semester 2**: 1.00\n"
            "  - **Semester 3**: 1.25\n"
            "  - **Semester 4**: 1.50\n"
            "  - **Semester 5**: 1.75\n"
            "  - **Semester 6**: 2.00\n"
            "  - **Semester 7**: 2.25\n"
            "  - **Semester 8 (Graduation)**: **2.50**\n\n"
            "Agar kisi semester mein student ka CGPA is threshold se kam ho to wo academic cease ho jata hai aur unhein poora semester repeat karna parta hai."
            f"{user_note_ur}"
        )
    else:
        reply = (
            "According to BIIT and HEC undergraduate policy:\n\n"
            "- **Degree Duration**: The standard undergraduate program is **8 semesters** (4 years). "
            "If courses need to be repeated or cleared, students are allowed up to a maximum limit of **12 registered semesters** to complete all degree requirements (students not finished after 12 semesters are dropped).\n"
            "- **Graduation Requirement**: The minimum cumulative CGPA required for degree completion and graduation is **2.50**.\n"
            "- **Semester-by-Semester Minimum Cumulative CGPA Progression**:\n"
            "  - **Semester 2**: Minimum **1.00**\n"
            "  - **Semester 3**: Minimum **1.25**\n"
            "  - **Semester 4**: Minimum **1.50**\n"
            "  - **Semester 5**: Minimum **1.75**\n"
            "  - **Semester 6**: Minimum **2.00**\n"
            "  - **Semester 7**: Minimum **2.25**\n"
            "  - **Semester 8 (Graduation)**: Minimum **2.50**\n\n"
            "Falling below the required cumulative CGPA threshold for a semester results in an academic cease, where the student is permitted to repeat the semester once."
            f"{user_note_en}"
        )

    return {"response": reply, "profile": profile}


def handle_course_drop_policy_node(state: AdvisorState) -> dict[str, Any]:
    """Retrieve and provide the official BIIT / HEC course drop and withdrawal policy dynamically from ChromaDB RAG."""
    query = state.get("query") or "Course drop and withdrawal policy"
    rag_knowledge = retrieve_knowledge(query)

    language = state.get("language", "english")
    emotion = (state.get("emotion") or "").lower()
    query_lower = query.lower()

    is_stressed = any(
        s in emotion for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in query_lower for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared"]
    )

    prefix_ur = "Pareshan mat hon! " if is_stressed else ""
    prefix_en = "Please don't worry! " if is_stressed else ""

    if language == "roman_urdu":
        reply = (
            f"{prefix_ur}BIIT aur HEC university policy ke mutabiq Course Drop aur Withdrawal ke qawaneen yeh hain:\n\n"
            "- **Course Drop Period (Add / Drop - Pehle 2 Haftay)**: Semester shuru hone ke pehle **2 hafton** ke andar aap koi bhi subject drop kar sakte hain. Is muddat mein drop kiya gaya course transcript par nahi aata aur koi academic penalty nahi hoti.\n"
            "- **Course Withdrawal Period (Mid-Term Se Pehle)**: 2 haftay guzarne ke baad se le kar **Mid-Term exams (8th week)** tak, aap Academic Advisor ki approval se course withdraw kar sakte hain. Transcript par **'W'** grade record hota hai, jo CGPA par asar nahi daalta, lekin tuition fees non-refundable hoti hain.\n"
            "- **Failed Courses ('F' Grade)**: Agar kisi course mein **'F'** grade aa jaye, to usey aglay semester mein re-register aur repeat karna lazmi hota hai.\n"
            "- **Minimum Credit Load (15 Credits)**: Koi bhi student aisa course drop nahi kar sakta jis se un ke registered semester credit hours mandatory minimum **15 credit hours** se kam ho jayein."
        )
    else:
        reply = (
            f"{prefix_en}According to official BIIT and HEC university policies, the Course Drop and Withdrawal rules are as follows:\n\n"
            "- **Course Drop Period (Add/Drop - First 2 Weeks)**: Students may drop a course within the first **2 weeks** of the semester. A course dropped during this period will not appear on the official transcript and carries no academic penalty.\n"
            "- **Course Withdrawal Period (Before Mid-Terms)**: From the 3rd week up to the **8th week (before Mid-Term exams)**, a student may officially withdraw from a course with advisor approval. A grade of **'W'** is recorded on the transcript; it does not affect CGPA, but tuition fees are non-refundable.\n"
            "- **Failed Courses ('F' Grade)**: Any course resulting in an **'F'** grade is classified as failed and must be re-registered and repeated in a subsequent semester.\n"
            "- **Minimum Semester Credit Ceiling**: A student cannot drop courses that reduce their registered semester load below the mandatory minimum of **15 credit hours**."
        )

    return {"response": reply, "knowledge": rag_knowledge}


def handle_semester_freeze_policy_node(state: AdvisorState) -> dict[str, Any]:
    """Retrieve and provide the official BIIT / HEC semester freeze policy dynamically from ChromaDB RAG."""
    query = state.get("query") or "Semester freeze policy"
    rag_knowledge = retrieve_knowledge(query)

    language = state.get("language", "english")
    emotion = (state.get("emotion") or "").lower()
    query_lower = query.lower()

    is_stressed = any(
        s in emotion for s in ["stress", "anxious", "frustrat", "sad", "fear", "panic", "overwhelm"]
    ) or any(
        s in query_lower for s in ["stress", "stressed", "anxious", "anxiety", "tension", "pareshan", "worried", "scared"]
    )

    prefix_ur = "Pareshan mat hon! " if is_stressed else ""
    prefix_en = "Please don't worry! " if is_stressed else ""

    if language == "roman_urdu":
        reply = (
            f"{prefix_ur}BIIT aur HEC university regulations ke mutabiq Semester Freeze policy yeh hai:\n\n"
            "- **Eligibility**: Kam az kam pehla semester pass karne ke baad regular students semester freeze ke liye apply kar sakte hain. First semester ke newly admitted students ko semester freeze ki ijazat nahi hoti.\n"
            "- **Maximum Limit**: Poori undergraduate degree ke doraan student maximum **2 semesters** freeze kar sakta hai.\n"
            "- **Degree Duration Impact**: Semester freeze karne se degree ka maximum permissible time extend nahi hota; poori degree ceiling limit **12 registered semesters** ke andar hi complete karni hoti hai.\n"
            "- **Application Deadline**: Semester shuru hone ke pehle **2 hafton** ke andar Director Office mein application submit karna lazmi hai. Tamam previous dues clear hona aur prescribed freeze fee ada karna zaroori hai."
        )
    else:
        reply = (
            f"{prefix_en}According to official BIIT and HEC university policies, the Semester Freeze regulations are:\n\n"
            "- **Eligibility**: Regular students who have completed at least their 1st semester are eligible. First-semester newly admitted students cannot freeze their semester under any circumstances.\n"
            "- **Maximum Permissible Freeze**: A student is allowed to freeze up to a maximum of **2 semesters** during their entire undergraduate degree.\n"
            "- **Degree Duration Ceiling**: Freezing a semester does not extend the maximum allowable degree duration. All degree requirements must still be completed within the absolute ceiling of **12 registered semesters**.\n"
            "- **Application Deadline**: Applications must be submitted to the Academic Department / Director's Office within the first **2 weeks** of the semester after clearing all financial dues and paying the freeze fee."
        )

    return {"response": reply, "knowledge": rag_knowledge}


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
