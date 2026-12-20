"""Read bundled policies and publish local Admin edits without changing the originals."""

from __future__ import annotations

import json
import re
from threading import Lock
from uuid import uuid4

from FYP2.core.config import KNOWLEDGE_DIR
from FYP2.models.policy_models import Policy, PolicyDraft, PolicyUpdate


DEFAULTS = KNOWLEDGE_DIR / "biit_student_policies.md"
PUBLISHED = KNOWLEDGE_DIR / "admin_policies.json"
_write_lock = Lock()


def _published() -> dict[str, Policy]:
    if not PUBLISHED.exists():
        return {}
    rows = json.loads(PUBLISHED.read_text(encoding="utf-8"))
    return {row["id"]: Policy(**row) for row in rows}


def policy_groups() -> tuple[dict[str, Policy], dict[str, Policy]]:
    """Keep edits in their original positions and separate out new policies."""
    published = _published()
    policies = {}
    for section in DEFAULTS.read_text(encoding="utf-8").split("\n## ")[1:]:
        title, _, body = section.partition("\n")
        content, _, roman = body.partition("\n### Roman Urdu\n")
        # Keep the original ID when the Admin changes a display title.
        key = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
        policies[key] = published.pop(key, None) or Policy(
            id=key, revision=0, title=title, content=content, roman_urdu=roman
        )
    return policies, published


def get_policies() -> dict[str, Policy]:
    bundled, added = policy_groups()
    return {**bundled, **added}


def save_policy(draft: PolicyDraft, policy_id: str | None = None) -> Policy:
    with _write_lock:
        policies = get_policies()
        revision = 1
        if policy_id is not None:
            if policy_id not in policies:
                raise KeyError(policy_id)
            current = policies[policy_id]
            if not isinstance(draft, PolicyUpdate) or draft.revision != current.revision:
                raise ValueError("This policy changed. Reopen it after refreshing the list.")
            revision = current.revision + 1

        title = " ".join(draft.title.split()).casefold()
        if any(" ".join(p.title.split()).casefold() == title and p.id != policy_id
               for p in policies.values()):
            raise ValueError("A policy with this title already exists.")

        policy = Policy(id=policy_id or uuid4().hex, revision=revision, title=draft.title,
                        content=draft.content, roman_urdu=draft.roman_urdu)
        policies[policy.id] = policy

        # Replace the file in one step so chat requests never see a partial save.
        rows = [p.model_dump() for p in policies.values() if p.revision > 0]
        temporary = PUBLISHED.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(PUBLISHED)
        return policy


def published_title_match(query: str) -> str | None:
    """Recognize a published title even when it contains another intent, e.g. 'Hostel Refund Policy'."""
    normalized = " ".join(query.casefold().split())
    for policy in sorted(_published().values(), key=lambda p: len(p.title), reverse=True):
        title = " ".join(policy.title.casefold().split())
        if normalized.strip(" ?.!") == title:
            return policy.id
        if " " in title and re.search(r"(?<!\w)" + re.escape(title) + r"(?!\w)", normalized):
            return policy.id
    return None
