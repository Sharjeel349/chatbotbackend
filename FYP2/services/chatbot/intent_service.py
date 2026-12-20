"""Recognize student questions and choose the advisor's next step."""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, TypedDict

from FYP2.services.chatbot.policy_service import published_title_match
from FYP2.services.voice.roman_urdu_service import contains_urdu_script, transliterate_urdu_to_roman


GREETING_PATTERNS = (
    "hi",
    "hello",
    "hey",
    "salam",
    "assalam",
    "assalam o alaikum",
    "assalamu alaikum",
    "aoa",
    "kaisa hai",
    "kaise ho",
    "kese ho",
    "kia hal hai",
    "kya hal hai",
    "good morning",
    "good afternoon",
    "good evening",
    "how are you",
)

IDENTITY_PATTERNS = (
    "arid number",
    "arid no",
    "registration number",
    "reg number",
    "reg no",
    "who am i",
    "my name",
    "know my arid",
    "know my reg",
    "mera arid",
    "mera registration",
    "mera roll",
    "mera naam",
    "meri registration",
    "meri id",
    "my id",
    "میرا نام",
    "میرا ایریڈ",
    "میرا رول نمبر",
)

DEGREE_COMPLETION_PATTERNS = (
    "degree complete",
    "degree mukammal",
    "degree finish",
    "degree pass",
    "degree ho jai",
    "degree ho jaye",
    "degree kab",
    "complete ho jai gy",
    "complete ho jaye gi",
    "complete ho sakti",
    "will my degree",
    "can i complete my degree",
    "will i graduate",
    "can i graduate",
    "degree khatam",
    "ڈگری مکمل",
    "ڈگری کمپلیٹ",
    "ڈگری ہو جائے گی",
    "ڈگری ہو جائیگی",
)

CGPA_PATTERNS = (
    "cgpa acha",
    "cgpa kaisa",
    "cgpa kitna",
    "cgpa kisa",
    "cgpa kess",
    "cgpa kesa",
    "cgpa kitna hai",
    "cgpa kitna he",
    "cgpa kitna ha",
    "mera cgpa",
    "meri cgpa",
    "mera gpa",
    "meri gpa",
    "gpa kaisa",
    "gpa kitna",
    "gpa acha",
    "gpa kesa",
    "my cgpa",
    "my gpa",
    "what is my cgpa",
    "what is my gpa",
    "is my cgpa",
    "is my gpa",
    "how is my cgpa",
    "how is my gpa",
    "vgpa",
    "kya mera cgpa",
    "kya meri cgpa",
    "current cgpa",
    "میرا cgpa",
    "میرا جی پی اے",
    "میرا سی جی پی اے",
    "کتنا ہے",
    "کتنا جی پی اے",
    "سی جی پی اے",
    "جی پی اے",
    "cgpa کتنا",
)

FAILED_COURSES_PATTERNS = (
    "koi course fail",
    "koi subject fail",
    "kya mera koi course fail",
    "kya koi course fail",
    "kya koi subject fail",
    "fail course",
    "failed course",
    "failed courses",
    "backlog",
    "backlogs",
    "fail subject",
    "failed subjects",
    "kya main fail",
    "kya mai fail",
    "kya me fail",
    "fail hoon",
    "fail hon",
    "fail hu",
    "any failed course",
    "any course failed",
    "did i fail",
    "have i failed",
    "courses fail",
    "course fail",
    "subject fail",
    "subjects fail",
    "subject fail ha kya kro",
    "subject fail hai kya karu",
    "course fail ha kya kro",
    "course fail hai kya karu",
    "fail hai kya karu",
    "fail ha kya kro",
    "fail he kya karu",
    "fail hai",
    "fail ha",
    "fail he",
    "fail hogya",
    "fail ho gya",
    "fail ho gaya",
    "course fail ho gaya",
    "subject fail ho gaya",
    "fail hua",
    "fail ho jaye",
    "agar subject fail ho",
    "agar course fail ho",
    "agar course fail ho jaye",
    "کوئی کورس فیل",
    "فیل کورس",
    "کوئی سبجیکٹ فیل",
    "فیل ہے",
    "فیل ہیں",
)

STUDENT_DETAILS_PATTERNS = (
    "sari details",
    "sari detail",
    "sari maloomat",
    "mery sari details",
    "meri sari details",
    "meri sari detail",
    "mera sara record",
    "mera record",
    "my details",
    "all my details",
    "complete details",
    "full details",
    "show my details",
    "tell my details",
    "sara record btao",
    "sari details btao",
    "meri details",
    "apni details",
    "student details",
    "academic details",
    "ساری ڈیٹیلز",
    "تمام معلومات",
    "سارا ریکارڈ",
    "میری ڈیٹیلز",
)

TEACHER_STRICTNESS_PATTERNS = (
    "grading level",
    "compare teachers",
    "compare instructors",
    "kis ke saath enroll",
    "kis teacher ke saath enroll",
    "kis ke sath enroll",
    "kis teacher ke sath enroll",
    "kon sa teacher parha raha",
    "konsa teacher parha raha",
    "kon parha raha",
    "which teacher should i enroll",
    "who is teaching",
    "کون سا ٹیچر سٹرکٹ",
    "کونسا ٹیچر سٹرکٹ",
    "سٹرکٹ ٹیچر",
    "کون سا ٹیچر سخت",
)

COURSE_DROP_POLICY_PATTERNS = (
    "course drop policy",
    "course drop",
    "drop policy",
    "course drop kya hai",
    "subject drop policy",
    "subject drop",
    "course withdraw",
    "course withdrawal",
    "withdrawal policy",
    "withdraw policy",
    "subject withdraw",
    "add/drop",
    "add drop",
    "drop karne ki policy",
    "کورس ڈراپ",
    "کورس ڈراپ پالیسی",
    "ڈراپ پالیسی",
    "ودڈرا پالیسی",
)

SEMESTER_FREEZE_POLICY_PATTERNS = (
    "semester freeze policy",
    "freeze policy",
    "semester freeze",
    "freeze semester",
    "can i freeze my semester",
    "can i freeze a semester",
    "freeze rules",
    "semester kaise freeze",
    "semester freeze karne",
    "freeze policy kya hai",
    "سمسٹر فریز",
    "فریز پالیسی",
)

SEMESTER_CGPA_POLICY_PATTERNS = (
    "minimum cgpa requirement",
    "cgpa requirement for every semester",
    "cgpa requirement for each semester",
    "minimum cgpa for every semester",
    "minimum cgpa for each semester",
    "minimum cgpa for semester",
    "cgpa progression",
    "minimum cgpa to graduate",
    "minimum cgpa for graduation",
    "graduation cgpa requirement",
    "graduation cgpa",
    "har semester ka cgpa",
    "har semester mein kitna cgpa",
    "har semester ke liye cgpa",
    "semester wise cgpa",
    "semester wise minimum cgpa",
    "cgpa per semester",
    "cgpa for each semester",
    "cgpa for every semester",
    "minimum cgpa required",
    "minimum cgpa policy",
    "cgpa policy",
    "minimum gpa requirement",
)

COURSE_PREREQUISITE_PATTERNS = (
    "prerequisite",
    "prerequisites",
    "prereq",
    "prereqs",
    "pre-req",
    "pre req",
    "pre-requisite",
    "pre requisite",
    "prerequistte",
    "prerequsite",
    "prerequistes",
    "pehle parhna",
    "pehle pass",
    "parhne ke liye pehle",
    "pre requisite kya",
    "prereq kya",
)


ACADEMIC_TERMS = {
    "course", "courses", "subject", "subjects", "semester", "semesters",
    "gpa", "cgpa", "exam", "exams", "examination", "test", "grade", "grades",
    "mark", "marks", "teacher", "teachers", "advisor", "advisors", "fee", "fees",
    "scholarship", "scholarships", "refund", "tuition",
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


class AdvisorState(TypedDict, total=False):
    query: str
    language: str  # "english" or "roman_urdu"
    detected_language: str  # "en", "ur", etc.
    emotion: str
    student_id: str
    session_id: int
    db_conn: Any
    intent: str  # "greeting" | "identity" | "irrelevant" | "academic"
    profile: Optional[Dict[str, Any]]
    student_context: Optional[Dict[str, Any]]
    knowledge: str
    policy_ids: list[str]
    prompt: str
    model: str
    response: Optional[str]
    error: Optional[str]


def classify_intent_node(state: AdvisorState) -> dict[str, Any]:
    """Classify the user intent into greeting, identity, degree_completion, cgpa, failed_courses, student_details, teacher_strictness, cgpa_policy, irrelevant, or academic."""
    query = (state.get("query") or "").strip()
    normalized = query.casefold()
    romanized = transliterate_urdu_to_roman(query).casefold().strip() if contains_urdu_script(query) else ""

    def matches(patterns):
        return any(p in normalized or (romanized and p in romanized) for p in patterns)

    # 1. Check for irrelevant / off-topic queries first
    if is_irrelevant_query(normalized) or (romanized and is_irrelevant_query(romanized)):
        return {"intent": "irrelevant"}

    # A specific published title takes priority over generic words like "refund".
    policy_id = published_title_match(query)
    if policy_id:
        return {"intent": "named_policy", "policy_ids": [policy_id]}

    grading_word = re.search(
        r"\b(strict|stricter|strictest|strictness|strickness|lenient|leniency|sakht|sakhti)\b",
        f"{normalized} {romanized}",
    )
    asks_about_grading = matches(TEACHER_STRICTNESS_PATTERNS) or (
        grading_word and not matches(("policy", "policies", "attendance rules", "deadline"))
    )

    fee_sections = []
    if matches(("scholarship", "scolarship", "financial aid",
                "سکالرشپ", "وظیفہ", "مالی امداد")) or (
        matches(("discount", "concession")) and matches(("fee", "tuition", "intermediate", "marks"))
    ):
        fee_sections.append("scholarship-policy-tuition-discounts-and-financial-aid")
    asks_for_refund = matches(("refund", "ریفنڈ", "فیس واپس")) or (
        matches(("fee", "tuition")) and matches(("wapas", "wapis", "waapas", "waapis"))
    )
    if asks_for_refund:
        fee_sections.append("fee-refund-policy")

    # 2. Check for greetings
    words = re.findall(r"[a-z]+", romanized if romanized else normalized)
    is_greeting = False
    if words and len(words) <= 5:
        if not any(w in words for w in ["cgpa", "gpa", "course", "courses", "degree", "exam", "exams", "fee", "fees", "result", "grade", "grades", "subject", "attendance", "semester", "vgpa", "fail", "details", "teacher"]):
            # Whole words keep "hi" inside "scholarship" from hiding a question.
            if any(re.search(r"\b" + re.escape(p) + r"\b", romanized or normalized) for p in GREETING_PATTERNS):
                is_greeting = True
    elif normalized in {"hi", "hello", "hey", "salam", "assalam", "assalam o alaikum"}:
        is_greeting = True

    if is_greeting and not asks_about_grading and not fee_sections:
        return {"intent": "greeting"}

    # 3. Check for student identity inquiries (ARID number, registration number, who am I)
    if matches(IDENTITY_PATTERNS):
        return {"intent": "identity"}

    # 4. Check for full student details / record overview
    if matches(STUDENT_DETAILS_PATTERNS):
        return {"intent": "student_details"}

    # 5. Check for course drop and withdrawal policy inquiries
    if matches(COURSE_DROP_POLICY_PATTERNS) or (
        asks_for_refund and matches(("withdraw", "drop")) and matches(("course", "subject"))
    ):
        return {"intent": "course_drop_policy"}

    # 6. Check for semester freeze policy inquiries
    if matches(SEMESTER_FREEZE_POLICY_PATTERNS):
        return {"intent": "semester_freeze_policy"}

    if fee_sections:
        return {"intent": "fee_policy", "policy_ids": fee_sections}

    # 7. Check for course prerequisite inquiries
    if matches(COURSE_PREREQUISITE_PATTERNS):
        if not any(w in normalized for w in ["how do", "how does", "work?", "work"]):
            return {"intent": "course_prerequisite"}

    # 7. Check for teacher strictness and course enrollment teacher inquiries
    if asks_about_grading:
        return {"intent": "teacher_strictness"}

    # 8. Check for failed courses / backlog inquiries (personal standing)
    if matches(FAILED_COURSES_PATTERNS) and not any(h in normalized for h in ["what if", "rules", "procedure", "kya hota"]):
        return {"intent": "failed_courses"}

    # 9. Check for degree completion inquiries
    if matches(DEGREE_COMPLETION_PATTERNS):
        return {"intent": "degree_completion"}

    # 10. Check for semester-wise CGPA & graduation policy inquiries
    if matches(SEMESTER_CGPA_POLICY_PATTERNS):
        return {"intent": "cgpa_policy"}

    # 11. Check for personal CGPA / GPA inquiries
    if matches(CGPA_PATTERNS):
        return {"intent": "cgpa"}

    # 12. All other questions are treated as academic
    return {"intent": "academic"}


def route_intent(state: AdvisorState) -> str:
    """Conditional edge selector based on the classified intent."""
    return state.get("intent", "academic")
