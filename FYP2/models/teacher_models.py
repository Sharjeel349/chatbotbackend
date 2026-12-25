from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel


class TeacherProfile(BaseModel):
    teacher_id: int
    user_id: int
    name: str
    email: str
    department: str
    designation: str
    advised_sections: List[str] = []
    advisory_sections: List[str] = []
    total_advisees_count: Optional[int] = 0


class AdviseeItem(BaseModel):
    student_id: str
    name: str
    email: Optional[str] = None
    semester: str
    section_code: str
    cgpa: Optional[float] = None
    academic_status: str  # "Good Standing", "Academic Warning", "Probation Risk"
    failed_courses_count: int = 0
    completed_credits: int = 0
    latest_emotion: Optional[str] = "Neutral"
    is_at_risk: Optional[bool] = False
    risk_reason: Optional[str] = None
    warning_count: Optional[int] = 0


class AtRiskStudentItem(BaseModel):
    student_id: str
    name: str
    section_code: str
    semester: str
    cgpa: Optional[float] = None
    min_required_cgpa: float
    risk_factors: List[str]
    failed_courses: List[str] = []
    recommended_action: str


class TeacherCourseOffering(BaseModel):
    offering_id: int
    course_id: str
    course_title: str
    credit_hours: int
    session: str
    section_code: str
    enrolled_count: int
    grade_distribution: Dict[str, int] = {}
    stressed_students_count: int = 0


class CourseOption(BaseModel):
    course_id: str
    title: str
    is_active: bool


class TeacherStrictness(BaseModel):
    teacher_id: int
    teacher_name: str
    sections: List[str]
    strictness_level: str
    total_graded: int
    a_rate: Optional[float]
    b_rate: Optional[float] = None
    c_rate: Optional[float] = None
    d_rate: Optional[float]
    f_rate: Optional[float]
    df_rate: Optional[float] = None
    comparable_grades: int
    peer_grades: int
    observed_df_rate: Optional[float]
    expected_df_rate: Optional[float]
    difference_pp: Optional[float]


class CourseStrictness(BaseModel):
    course_id: str
    title: str
    teachers: List[TeacherStrictness]


class QuestionCounts(BaseModel):
    suggestive_questions: int
    informational_questions: int
    pending_questions: int


class QueryTopic(QuestionCounts):
    topic: str
    source: str
    questions: int
    unique_students: int
    stress_questions: int
    previous_questions: int
    change_percent: Optional[float]
    daily_counts: List[int]


TrendScope = Literal["advisees", "overall"]


class QueryTrends(QuestionCounts):
    teacher_id: Optional[int]
    scope: TrendScope
    start_date: date
    end_date: date
    previous_start_date: date
    previous_end_date: date
    total_questions: int
    unique_students: int
    dates: List[date]
    topics: List[QueryTopic]


class SuggestiveQuestion(BaseModel):
    topic: str
    text: str


class AdviseeQuestion(SuggestiveQuestion):
    student_id: str


class SubjectStressedStudentItem(BaseModel):
    student_id: str
    name: str
    cgpa: Optional[float] = None
    semester: str
    section_code: str
    latest_emotion: str
    stress_messages_count: int
    latest_stress_at: Optional[datetime] = None


class SubjectStressSummary(BaseModel):
    course_id: str
    course_title: str
    stressed_students_count: int
    stress_messages_count: int


class SubjectStressItem(SubjectStressSummary):
    latest_stress_at: Optional[datetime] = None
    students: List[SubjectStressedStudentItem] = []


class CognitiveAnalyticsResponse(BaseModel):
    total_evaluations: int
    dominant_state: str
    mind_state_percentages: Dict[str, float]
    recent_eeg_records: List[Dict[str, Any]]
    insights: List[str]


class StudentAcademicBrief(BaseModel):
    student_id: str
    name: str
    cgpa: Optional[float]
    semester: str
    section_code: str
    completed_credits: int
    current_enrolled_courses: List[Dict[str, Any]]
    failed_courses: List[Dict[str, Any]]
    prerequisite_blockers: List[Dict[str, Any]]
    ai_advisor_summary: str


class AdvisoryNoteCreate(BaseModel):
    teacher_id: int
    student_id: str
    note_text: str
    action_plan: Optional[str] = None


class AdvisoryNoteResponse(BaseModel):
    note_id: int
    teacher_id: int
    student_id: str
    teacher_name: Optional[str] = None
    note_text: str
    action_plan: Optional[str] = None
    created_at: Optional[datetime] = None


class VoicePreferenceUpdateRequest(BaseModel):
    preferred_voice: str


class ChatUsageSummary(BaseModel):
    discipline: str
    semester: str
    active_students: int
    flagged_students: int
    flagged_percentage: float
