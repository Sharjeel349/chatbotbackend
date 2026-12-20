"""Connect intent detection, prepared answers, knowledge retrieval and generation."""

from __future__ import annotations

import logging
import re
from typing import Any

from langgraph.graph import END, START, StateGraph

from FYP2.core.config import OLLAMA_MODEL_ENGLISH, OLLAMA_MODEL_ROMAN_URDU
from FYP2.services.chatbot.course_answers import (
    handle_cgpa_policy_node, handle_course_drop_policy_node, handle_course_prerequisite_node,
    handle_policy_node,
    handle_semester_freeze_policy_node, handle_teacher_strictness_node,
)
from FYP2.services.chatbot.intent_service import AdvisorState, classify_intent_node, route_intent
from FYP2.services.chatbot.knowledge_service import retrieve_knowledge
from FYP2.services.chatbot.llm_service import stream_llm_reply
from FYP2.services.chatbot.prompt_service import build_prompt, build_student_context
from FYP2.services.chatbot.student_answers import (
    handle_cgpa_node, handle_degree_node, handle_failed_courses_node, handle_greeting_node,
    handle_identity_node, handle_irrelevant_node, handle_student_details_node,
)
from FYP2.services.voice.roman_urdu_service import contains_urdu_script

logger = logging.getLogger(__name__)


def retrieve_knowledge_node(state: AdvisorState) -> dict[str, Any]:
    """Retrieve university policy knowledge and student DB context, then prepare prompt."""
    query = state.get("query", "")
    session_id = state.get("session_id", 0)
    student_id = state.get("student_id", "")
    db_conn = state.get("db_conn")
    language = state.get("language", "english")
    emotion = state.get("emotion", "Neutral")

    # 1. Fetch DB records into student context (without any hardcoded DB answers)
    if db_conn and student_id:
        context = build_student_context(query, session_id, student_id, db_conn)
    else:
        context = {"profile": state.get("profile") or {}}

    # 2. Retrieve matching university rules from knowledge base
    knowledge = retrieve_knowledge(query)

    # 3. Build prompt for LLM
    prompt = build_prompt(query, language, emotion, context, knowledge)
    model = (
        OLLAMA_MODEL_ROMAN_URDU if language == "roman_urdu" else OLLAMA_MODEL_ENGLISH
    )

    return {
        "student_context": context,
        "knowledge": knowledge,
        "prompt": prompt,
        "model": model,
    }


def generate_response_node(state: AdvisorState) -> dict[str, Any]:
    """Invoke the LLM model to generate the final response for academic queries."""
    prompt = state.get("prompt", "")
    model = state.get("model", OLLAMA_MODEL_ENGLISH)
    language = state.get("language", "english")

    chunks: list[str] = []
    script_violation = False
    try:
        for token in stream_llm_reply(prompt, model):
            chunks.append(token)
            if language == "roman_urdu" and contains_urdu_script(token):
                script_violation = True

        reply = "".join(chunks).strip()
        if language == "roman_urdu":
            # Strip English bracket translations
            reply = re.sub(r"\s*\([A-Za-z0-9\s,.'’?!]+\)", "", reply).strip()

        if script_violation or (
            language == "roman_urdu" and contains_urdu_script(reply)
        ):
            reply = (
                "Maazrat, main jawab Roman Urdu mein tayar nahi kar saka. "
                "Meherbani karke dobara koshish karein."
            )
    except Exception:
        logger.exception("LLM generation node failed in LangGraph")
        reply = (
            "AI model abhi available nahi hai, thori dair baad dobara koshish karein."
            if language == "roman_urdu"
            else "The AI model is unavailable. Please try again shortly."
        )

    if not reply:
        reply = (
            "Main is sawal ka jawab abhi tayar nahi kar saka."
            if language == "roman_urdu"
            else "I could not prepare an answer to that question."
        )

    return {"response": reply}


def create_advisor_graph():
    """Every prepared answer finishes immediately. Other questions use the model."""
    workflow = StateGraph(AdvisorState)
    workflow.add_node("classify_intent", classify_intent_node)
    workflow.add_edge(START, "classify_intent")

    handlers = {
        "greeting": handle_greeting_node,
        "identity": handle_identity_node,
        "degree_completion": handle_degree_node,
        "cgpa": handle_cgpa_node,
        "cgpa_policy": handle_cgpa_policy_node,
        "course_drop_policy": handle_course_drop_policy_node,
        "fee_policy": handle_policy_node,
        "named_policy": handle_policy_node,
        "semester_freeze_policy": handle_semester_freeze_policy_node,
        "failed_courses": handle_failed_courses_node,
        "student_details": handle_student_details_node,
        "teacher_strictness": handle_teacher_strictness_node,
        "course_prerequisite": handle_course_prerequisite_node,
        "irrelevant": handle_irrelevant_node,
    }
    routes = {"academic": "retrieve_knowledge"}
    for intent, handler in handlers.items():
        name = f"handle_{intent}"
        workflow.add_node(name, handler)
        workflow.add_edge(name, END)
        routes[intent] = name

    workflow.add_node("retrieve_knowledge", retrieve_knowledge_node)
    workflow.add_node("generate_response", generate_response_node)
    workflow.add_conditional_edges("classify_intent", route_intent, routes)
    workflow.add_edge("retrieve_knowledge", "generate_response")
    workflow.add_edge("generate_response", END)
    return workflow.compile()


advisor_graph = create_advisor_graph()
