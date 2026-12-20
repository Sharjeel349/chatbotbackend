"""Permissions shared by question reports and advisor follow-ups."""

from fastapi import HTTPException

from FYP2.services import auth_service


def require_report_role(credentials, role):
    session = auth_service.report_session(credentials.credentials) if credentials else None
    if not session:
        raise HTTPException(status_code=401, detail="Please log in again.")
    if session["role"] != role:
        raise HTTPException(status_code=403, detail="This report is unavailable for your role.")
    return session


def require_advisor(credentials, teacher_id):
    session = require_report_role(credentials, "teacher")
    if not teacher_id or session["teacher_id"] != teacher_id:
        raise HTTPException(status_code=403, detail="Only the assigned advisor can do this.")


def require_advisee(credentials, teacher_id, student_id, db):
    # Recheck the assignment in case the student moved sections after the list loaded.
    require_advisor(credentials, teacher_id)
    with db.cursor() as cur:
        cur.execute("""
            SELECT 1 FROM Student s
            JOIN Class_Section cs ON cs.section_id = s.section_id
            WHERE s.sid = %s AND cs.advisor_id = %s
        """, (student_id, teacher_id))
        if not cur.fetchone():
            raise HTTPException(status_code=403, detail="This student is not assigned to you.")
