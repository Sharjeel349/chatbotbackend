import logging
from datetime import date
from typing import List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import FileResponse
from fastapi.security import HTTPBearer

from FYP2.api.report_access import require_report_role, require_advisor, require_advisee
from FYP2.core.config import BASE_DIR
from FYP2.core.database import get_db
from FYP2.models import teacher_models
from FYP2.services import teacher_service
from FYP2.services.analytics import stress_service, strictness_service, trend_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/teacher", tags=["Teacher & Academic Advisor"])


@router.get("/{teacher_id}/profile", response_model=teacher_models.TeacherProfile)
def get_teacher_profile(teacher_id: int, db=Depends(get_db)):
    """Fetch teacher profile along with assigned advisory class sections."""
    profile = teacher_service.get_teacher_profile(teacher_id, db)
    if not profile:
        raise HTTPException(status_code=404, detail="Teacher not found")
    return profile


@router.get("/{teacher_id}/advisees", response_model=List[teacher_models.AdviseeItem])
def get_teacher_advisees(teacher_id: int, db=Depends(get_db)):
    """List all students across class sections advised by this teacher, sorted by academic standing."""
    return teacher_service.get_teacher_advisees(teacher_id, db)


@router.get("/{teacher_id}/at-risk-students", response_model=List[teacher_models.AtRiskStudentItem])
def get_at_risk_students(teacher_id: int, db=Depends(get_db)):
    """
    Early warning radar: returns students with CGPA below the university threshold
    or with multiple course failures.
    """
    return teacher_service.get_at_risk_students(teacher_id, db)


@router.get("/{teacher_id}/cognitive-analytics", response_model=teacher_models.CognitiveAnalyticsResponse)
def get_cognitive_analytics(teacher_id: int, db=Depends(get_db)):
    """
    Retrieve real-time and aggregated EEG mind-state analytics (Attentive, Confused, Stressed, Neutral).
    """
    return stress_service.get_eeg_cognitive_analytics(teacher_id, db)


@router.get("/{teacher_id}/courses", response_model=List[teacher_models.TeacherCourseOffering])
def get_teacher_courses(
    teacher_id: int,
    response: Response,
    credentials=Depends(HTTPBearer(auto_error=False)),
    db=Depends(get_db),
):
    """List courses enrolled by students in the class sections advised by this advisor."""
    require_advisor(credentials, teacher_id)
    response.headers["Cache-Control"] = "private, no-store"
    return teacher_service.get_teacher_courses(teacher_id, db)


@router.get("/courses", response_model=List[teacher_models.CourseOption])
def get_course_options(db=Depends(get_db)):
    """Course picker for teacher strictness, with active offerings first."""
    return strictness_service.get_course_options(db)


@router.get("/courses/{course_id}/strictness", response_model=teacher_models.CourseStrictness)
def get_course_strictness(course_id: str, db=Depends(get_db)):
    """Compare current teachers using historical D/F rates for this course.

    The A, B, C, D, F and combined df_rate percentages cover all completed
    grades for this teacher and course. They are null if there are no grades.
    Only observed_df_rate and expected_df_rate use GPA-matched groups.
    The difference is in percentage points. A known course without active
    offerings returns an empty list of teachers.
    """
    report = strictness_service.get_course_strictness(course_id, db)
    if report is None:
        raise HTTPException(status_code=404, detail="Course not found")
    return report


@router.get("/query-trends", response_model=teacher_models.QueryTrends)
@router.get("/{teacher_id}/query-trends", response_model=teacher_models.QueryTrends)
def get_query_trends(
    response: Response,
    teacher_id: Optional[int] = None,
    scope: teacher_models.TrendScope = "advisees",
    days: int = Query(30, ge=1, le=365),
    end_date: Optional[date] = None,
    credentials=Depends(HTTPBearer(auto_error=False)),
    db=Depends(get_db),
):
    """Compare question topics with the preceding period of equal length.

    Advisees is the default. Overall requires an Admin session and no teacher ID.
    The end date is inclusive. Each topic's daily counts follow the dates array.
    The percentage change is null when there was no previous activity.
    Suggestive questions ask for advice. Pending questions await classification.
    """
    if scope == "overall":
        require_report_role(credentials, "admin")
        response.headers["Cache-Control"] = "private, no-store"
    elif teacher_id is None:
        raise HTTPException(status_code=422, detail="A teacher ID is required for advisee trends.")
    return trend_service.get_query_trends(teacher_id, days, end_date, db, scope=scope)


@router.get("/{teacher_id}/query-trends/dashboard", response_class=FileResponse)
def query_trends_dashboard(teacher_id: int):
    """View the advisor's topic breakdown and daily activity."""
    return FileResponse(BASE_DIR / "static" / "query_trends.html")


@router.get("/suggestive-questions", response_model=List[teacher_models.SuggestiveQuestion])
def get_overall_suggestive_questions(
    response: Response,
    days: int = Query(30, ge=1, le=365),
    end_date: Optional[date] = None,
    credentials=Depends(HTTPBearer(auto_error=False)),
    db=Depends(get_db),
):
    """Admin-only list of masked question text and topic, without student IDs."""
    require_report_role(credentials, "admin")
    response.headers["Cache-Control"] = "private, no-store"
    return trend_service.get_suggestive_questions(None, days, end_date, db, scope="overall")


@router.get("/{teacher_id}/suggestive-questions", response_model=List[teacher_models.AdviseeQuestion])
def get_suggestive_questions(
    teacher_id: int,
    response: Response,
    days: int = Query(30, ge=1, le=365),
    end_date: Optional[date] = None,
    credentials=Depends(HTTPBearer(auto_error=False)),
    db=Depends(get_db),
):
    """Read masked advice requests with IDs for the signed-in advisor's advisees."""
    require_advisor(credentials, teacher_id)
    response.headers["Cache-Control"] = "private, no-store"
    return trend_service.get_suggestive_questions(teacher_id, days, end_date, db)


@router.get("/subject-stress", response_model=List[teacher_models.SubjectStressSummary])
def get_overall_subject_stress(
    response: Response,
    days: int = Query(30, ge=1, le=365),
    end_date: Optional[date] = None,
    credentials=Depends(HTTPBearer(auto_error=False)),
    db=Depends(get_db),
):
    """Counts per subject across all students. Only Admins can access this summary."""
    require_report_role(credentials, "admin")
    response.headers["Cache-Control"] = "private, no-store"
    return stress_service.get_overall_subject_stress(days, end_date, db)


@router.get("/{teacher_id}/subject-stress", response_model=List[teacher_models.SubjectStressItem])
def get_subject_wise_stress(
    teacher_id: int,
    response: Response,
    course_id: Optional[str] = None,
    scope: Literal["advisees", "taught"] = "advisees",
    credentials=Depends(HTTPBearer(auto_error=False)),
    db=Depends(get_db),
):
    """Return subject-wise stressed students grouped by course for this advisor's class."""
    require_advisor(credentials, teacher_id)
    response.headers["Cache-Control"] = "private, no-store"
    return stress_service.get_subject_wise_stress(teacher_id, course_id, scope, db)


@router.get("/student/{student_id}/brief", response_model=teacher_models.StudentAcademicBrief)
def get_student_academic_brief(student_id: str, db=Depends(get_db)):
    """360-degree academic executive brief for a student with AI-generated advisor summary."""
    brief = teacher_service.get_student_academic_brief(student_id, db)
    if not brief:
        raise HTTPException(status_code=404, detail="Student not found")
    return brief


@router.post("/advisory-notes", response_model=teacher_models.AdvisoryNoteResponse)
def create_advisory_note(
    note: teacher_models.AdvisoryNoteCreate,
    credentials=Depends(HTTPBearer(auto_error=False)),
    db=Depends(get_db),
):
    """Save an advisor 1-on-1 counseling note and action plan."""
    require_advisee(credentials, note.teacher_id, note.student_id, db)
    saved = teacher_service.save_advisory_note(
        teacher_id=note.teacher_id,
        student_id=note.student_id,
        note_text=note.note_text,
        action_plan=note.action_plan,
        db_conn=db,
    )
    return saved


@router.get("/student/{student_id}/advisory-notes", response_model=List[teacher_models.AdvisoryNoteResponse])
def get_student_advisory_notes(student_id: str, db=Depends(get_db)):
    """Fetch history of counseling notes recorded for this student."""
    return teacher_service.get_advisory_notes(student_id, db)


@router.get("/chat-usage", response_model=List[teacher_models.ChatUsageSummary])
def get_chat_usage(
    start_date: date, end_date: date, response: Response,
    credentials=Depends(HTTPBearer(auto_error=False)), db=Depends(get_db),
):
    require_report_role(credentials, "admin")
    if end_date < start_date:
        raise HTTPException(status_code=422, detail="End date must be on or after start date")
    response.headers["Cache-Control"] = "private, no-store"
    return stress_service.get_chat_usage(start_date, end_date, db)
