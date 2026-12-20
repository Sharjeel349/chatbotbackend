from fastapi import APIRouter, HTTPException, Depends, Response
from fastapi.security import HTTPBearer
from FYP2.core.database import get_db
from FYP2.models import auth_models
from FYP2.services import auth_service

router = APIRouter(prefix="/api/auth", tags=["Auth"])


@router.post("/login", response_model=auth_models.AuthResponse, response_model_exclude_unset=True)
def login(credentials: auth_models.LoginRequest, response: Response, db=Depends(get_db)):
    row = auth_service.authenticate_user(credentials.email, credentials.password, db)

    if not row:
        raise HTTPException(status_code=401, detail="Invalid email or password")

    result = {
        "user_id": row["user_id"],
        "student_id": row.get("student_id"),
        "teacher_id": row.get("teacher_id"),
        "name": row["name"],
        "role": row["role"],
        "message": "Login successful"
    }
    role = row["role"].lower()
    if role == "admin" or (role == "teacher" and row.get("teacher_id")):
        result["advisor_token"] = auth_service.start_report_session(role, row.get("teacher_id"))
    response.headers["Cache-Control"] = "no-store"
    return result


@router.post("/logout", status_code=204)
def logout(credentials=Depends(HTTPBearer(auto_error=False))):
    """End the current report session."""
    if credentials:
        auth_service.end_report_session(credentials.credentials)


