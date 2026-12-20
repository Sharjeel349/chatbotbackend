"""Admin-only access to student-facing university policies."""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Response
from fastapi.security import HTTPBearer

from FYP2.api.report_access import require_report_role
from FYP2.models.policy_models import Policy, PolicyDraft, PolicyUpdate
from FYP2.services.chatbot import knowledge_service, policy_service


def require_admin(response: Response, credentials=Depends(HTTPBearer(auto_error=False))):
    require_report_role(credentials, "admin")
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(prefix="/api/admin/policies", tags=["Policies"], dependencies=[Depends(require_admin)])


@router.get("", response_model=list[Policy])
def list_policies():
    return list(policy_service.get_policies().values())


def _publish(draft: PolicyDraft, tasks: BackgroundTasks, policy_id: str | None = None):
    try:
        saved = policy_service.save_policy(draft, policy_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Policy not found.")
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))
    except OSError:
        raise HTTPException(status_code=500, detail="Could not save the policy. Check server storage.")
    tasks.add_task(knowledge_service.refresh_policy_index)
    return saved


@router.post("", response_model=Policy, status_code=201)
def add_policy(draft: PolicyDraft, tasks: BackgroundTasks):
    return _publish(draft, tasks)


@router.put("/{policy_id}", response_model=Policy)
def edit_policy(policy_id: str, draft: PolicyUpdate, tasks: BackgroundTasks):
    return _publish(draft, tasks, policy_id)
