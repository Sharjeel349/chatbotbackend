from __future__ import annotations

import logging
import re
from functools import lru_cache
from threading import Lock

from FYP2.core import ollama
from FYP2.core.config import CHROMA_DIR, EMBED_MODEL, KNOWLEDGE_DIR
from FYP2.services.chatbot import policy_service

logger = logging.getLogger(__name__)
_index_lock = Lock()

_RETRIEVAL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "have", "has", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or",
    "the", "to", "what", "when", "where", "which", "who", "why", "will", "with", "you",
    "kya", "hai", "hain", "ka", "ki", "ke", "ko", "se", "me", "mein", "par",
}

EXPANSIONS = {
    "سمسٹر": "semester",
    "فریز": "freeze",
    "کورس": "course",
    "سبجیکٹ": "course",
    "پروگرامنگ": "programming",
    "استاد": "teacher",
    "ٹیچر": "teacher",
    "گریڈ": "grade",
    "نتیجہ": "result",
    "سی جی پی اے": "cgpa",
    "حاضری": "attendance",
    "امتحان": "exam examination",
    "داخلہ": "admission eligibility",
    "فیس": "fee",
    "سکالرشپ": "scholarship",
    "مالی امداد": "financial aid",
    "ریفنڈ": "fee refund",
    "فیس واپس": "fee refund",
    "قسط": "installment fee",
    "نقل": "cheating penalty",
    "hazri": "attendance",
    "haziri": "attendance",
    "chutti": "leave attendance",
    "dakhla": "admission eligibility",
    "scholarships": "scholarship",
    "refund": "fee refund",
    "fee wapas": "fee refund",
    "fees wapas": "fee refund",
    "installment": "fee payment installment",
    "qist": "installment fee",
    "qiston": "installment fee",
    "kist": "installment fee",
    "imtihan": "exam examination",
    "paper": "exam examination",
    "naqal": "cheating penalty",
    "cheat": "cheating",
    "for ease": "freeze",
    "forease": "freeze",
    "freeze": "freeze",
    "freezing": "freeze",
    "gpas": "gpa cgpa",
    "cgpa": "cgpa gpa",
    "seventh": "semester 7",
    "sixth": "semester 6",
    "fifth": "semester 5",
    "fourth": "semester 4",
    "third": "semester 3",
    "second": "semester 2",
    "eighth": "semester 8",
    "first": "semester 1",
    "saatwan": "semester 7",
    "chattha": "semester 6",
    "panchwan": "semester 5",
    "chotha": "semester 4",
    "teesra": "semester 3",
    "doosra": "semester 2",
    "promote": "promotion progression",
    "promotion": "promotion progression",
    "drop": "course drop withdrawal",
    "dropped": "course drop withdrawal",
    "withdraw": "course drop withdrawal",
    "fail": "failed drop repeat course grade f",
    "failed": "fail drop repeat course grade f",
    "failing": "fail drop repeat course grade f",
    "فیل": "fail drop repeat course grade f",
    "repeat": "repeat course failed cease",
    "repeating": "repeat course failed cease",
}


def _policy_text(policy) -> str:
    text = f"## {policy.title}\n{policy.content}"
    if policy.roman_urdu:
        text += f"\n\n### Roman Urdu\n{policy.roman_urdu}"
    return text


def knowledge_files():
    """Use the same effective policy text for live chat and manual index rebuilds."""
    added = {}
    for path in sorted(KNOWLEDGE_DIR.glob("*.md")):
        if path == policy_service.DEFAULTS:
            bundled, added = policy_service.policy_groups()
            sections = ["# BIIT Student Policies and Guidelines"]
            sections.extend(_policy_text(policy) for policy in bundled.values())
        else:
            text = path.read_text(encoding="utf-8")
            sections = [s.strip() for s in re.split(r"\n(?=## )", text) if s.strip()]
        yield path, sections
    # Appending keeps the existing Chroma section IDs stable on every new publish.
    if added:
        yield policy_service.PUBLISHED, [_policy_text(policy) for policy in added.values()]


def get_knowledge_sections() -> list[str]:
    return [section for _, sections in knowledge_files() for section in sections]


def _get_local_embedding(text: str) -> list[float] | None:
    try:
        res = ollama.post(
            "embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            # A cold local model can take a few seconds to load alongside Qwen.
            timeout=(3, 30),
        )
        if res.status_code == 200:
            return res.json().get("embedding")
    except Exception:
        pass
    return None


@lru_cache(maxsize=1)
def get_chroma_collection(sections: tuple[str, ...] = ()):
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        col = client.get_or_create_collection("biit_policies", embedding_function=None)
        # Inserting a Markdown section can also move later sections to new IDs.
        stored = col.get(include=["documents"])
        existing = dict(zip(stored["ids"], stored["documents"]))
        changes = {
            f"sec_{i}": section
            for i, section in enumerate(sections or get_knowledge_sections())
            if existing.get(f"sec_{i}") != section
        }
        if changes:
            docs = list(changes.values())
            embeddings = []
            for doc in docs:
                embedding = _get_local_embedding(doc)
                if not embedding:
                    logger.warning("Policy embeddings unavailable, using local text search")
                    return None
                embeddings.append(embedding)
            col.upsert(
                ids=list(changes),
                documents=docs,
                metadatas=[{"heading": doc.splitlines()[0].lstrip("# ")} for doc in docs],
                embeddings=embeddings,
            )
            logger.info("Updated %d policy sections in ChromaDB", len(docs))
        return col
    except Exception:
        logger.exception("ChromaDB initialization failed, falling back to lexical retrieval")
        return None


def refresh_policy_index(*, wait: bool = True):
    """Serialize index updates. Student searches can use text while a publish is indexing."""
    if not _index_lock.acquire(blocking=wait):
        return get_knowledge_sections(), None
    try:
        # Read after taking the lock so queued publishes always use the latest text.
        sections = tuple(get_knowledge_sections())
        collection = get_chroma_collection(sections)
        if collection is None:
            # A temporary Ollama outage must not cache a failed refresh indefinitely.
            get_chroma_collection.cache_clear()
        return sections, collection
    finally:
        _index_lock.release()


def lexical_search(query: str, sections=None) -> str:
    normalized = query.casefold()
    for source, replacement in EXPANSIONS.items():
        if source in normalized:
            normalized += f" {replacement}"

    raw_query_terms = set(re.findall(r"[a-z0-9]+", normalized))
    query_terms = (raw_query_terms - _RETRIEVAL_STOPWORDS) or raw_query_terms
    if not query_terms:
        return ""

    ranked: list[tuple[int, str]] = []
    for section in sections or get_knowledge_sections():
        section_lower = section.casefold()
        section_terms = set(re.findall(r"[a-z0-9]+", section_lower))
        heading = section.splitlines()[0].casefold() if section else ""
        heading_terms = set(re.findall(r"[a-z0-9]+", heading))
        score = len(query_terms & section_terms) + 4 * len(query_terms & heading_terms)
        for term in query_terms:
            if term in heading:
                score += 5
        if score:
            ranked.append((score, section))

    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked:
        return ""
    return ranked[0][1][:1700].strip()


def retrieve_knowledge(query: str) -> str:
    """Retrieve policy knowledge using offline Hybrid Search (ChromaDB + Lexical fallback)."""
    # Correct this speech recognition error before embedding the policy query.
    query = re.sub(r"\bsemester\s+for\s*ease\b", "semester freeze", query, flags=re.I)
    sections, col = refresh_policy_index(wait=False)
    # 1. Try dense vector search using local ChromaDB
    try:
        if col is not None and col.count() > 0:
            q_emb = _get_local_embedding(query)
            if q_emb:
                results = col.query(query_embeddings=[q_emb], n_results=2)
                docs = results.get("documents", [[]])[0]
                if docs and all(doc in sections for doc in docs):
                    combined = "\n\n".join(docs)
                    return combined[:1700].strip()
    except Exception:
        logger.exception("Vector retrieval encountered an issue, defaulting to lexical search")

    # 2. Resilient lexical retrieval
    return lexical_search(query, sections)
