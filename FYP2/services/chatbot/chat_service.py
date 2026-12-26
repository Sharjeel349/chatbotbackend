"""Shared advisor replies and typed chat requests."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from FYP2.core.config import AUDIO_DIR, OLLAMA_MODEL_ENGLISH
from FYP2.core.database import safe_rollback
from FYP2.services.analytics.stress_service import get_latest_emotion
from FYP2.services.chatbot import llm_service
from FYP2.services.chatbot.advisor_graph import advisor_graph
from FYP2.services.chatbot.intent_service import AdvisorState
from FYP2.services.chatbot.message_service import get_session_student_id, save_exchange
from FYP2.services.student_service import get_student_voice_preference
from FYP2.services.voice.roman_urdu_service import (
    clean_and_normalize_roman_urdu, contains_urdu_script, response_language,
)
from FYP2.services.voice.tts_service import synthesize_speech

logger = logging.getLogger(__name__)


def prepare_reply(state: AdvisorState, timings: dict, started: float):
    """Return a prepared reply or the prompt and model for a generated reply."""
    for event in advisor_graph.stream(state):
        for name, result in event.items():
            if name.startswith("handle_"):
                return result.get("response"), None, None
            if name == "retrieve_knowledge":
                timings["context"] = round((time.perf_counter() - started) * 1000)
                return None, result.get("prompt", ""), result.get("model", OLLAMA_MODEL_ENGLISH)
    return None, None, None


#def finalize_reply(reply: str | None, language: str) -> str:
    if not reply:
        reply = (
            "Main is sawal ka jawab abhi tayar nahi kar saka."
            if language == "roman_urdu"
            else "I could not prepare an answer to that question."
        )

    if language == "roman_urdu" and contains_urdu_script(reply):
        logger.warning("Model returned Urdu script despite Roman Urdu instruction")
        reply = (
            "Maazrat, main jawab Roman Urdu mein tayar nahi kar saka. "
            "Meherbani karke dobara koshish karein."
        )
    return reply

def finalize_reply(reply: str | None, language: str) -> str:
   logger.info("FINALIZE INPUT: %r", reply)
   logger.info("REPLY TYPE: %s", type(reply).__name__)

   if not reply or not reply.strip():
       logger.error("EMPTY MODEL RESPONSE")
       reply = (
           "Main is sawal ka jawab abhi tayar nahi kar saka."
           if language == "roman_urdu"
           else "I could not prepare an answer to that question."
       )

   if language == "roman_urdu" and contains_urdu_script(reply):
       logger.warning("MODEL RETURNED URDU SCRIPT: %r", reply)
       reply = (
           "Maazrat, main jawab Roman Urdu mein tayar nahi kar saka. "
           "Meherbani karke dobara koshish karein."
       )

   return reply


def process_text_chat(
    session_id: int,
    message: str,
    db_conn,
    student_id: str | None = None,
    emotion: str | None = None,
    generate_audio: bool = False,
) -> dict[str, Any]:
    """Process a typed text message through the academic advisor graph."""
    started = time.perf_counter()
    timings: dict[str, int] = {}

    raw_user_text = message.strip()
    if not raw_user_text:
        raise ValueError("Message cannot be empty")

    # Look up student_id if not explicitly provided
    if not student_id and db_conn:
        try:
            student_id = get_session_student_id(session_id, db_conn)
        except Exception:
            safe_rollback(db_conn)

    if not student_id:
        student_id = ""

    # Language and script detection
    if contains_urdu_script(raw_user_text):
        detected_language = "ur"
        display_text = clean_and_normalize_roman_urdu(raw_user_text)
    else:
        lang_probe = response_language("en", raw_user_text)
        detected_language = "ur" if lang_probe == "roman_urdu" else "en"
        display_text = raw_user_text

    language = response_language(detected_language, display_text)

    # Determine emotion
    if not emotion or emotion.strip().upper() == "NEUTRAL":
        user_emotion = get_latest_emotion(db_conn, session_id=session_id)
    else:
        user_emotion = emotion.strip()

    stage = time.perf_counter()
    graph_state: AdvisorState = {
        "query": raw_user_text,
        "language": language,
        "detected_language": detected_language,
        "emotion": user_emotion,
        "student_id": student_id,
        "session_id": session_id,
        "db_conn": db_conn,
    }

    reply, prompt, model = prepare_reply(graph_state, timings, stage)

    if not reply and prompt and model:
        stage = time.perf_counter()
        chunks: list[str] = []
        try:
            for token in llm_service.stream_llm_reply(prompt, model):
                chunks.append(token)
            reply = llm_service.clean_model_reply("".join(chunks).strip(), language)
        except Exception:
            logger.exception("Ollama generation failed for text chat")
            reply = (
                "AI model abhi available nahi hai, thori dair baad dobara koshish karein."
                if language == "roman_urdu"
                else "The AI model is unavailable. Please try again shortly."
            )
        timings["generation"] = round((time.perf_counter() - stage) * 1000)

    reply = finalize_reply(reply, language)

    bot_audio_url: str | None = None
    if generate_audio:
        stage = time.perf_counter()
        unique_id = uuid.uuid4().hex
        bot_audio_path = AUDIO_DIR / f"bot_{unique_id}.wav"
        preferred_voice = None
        if student_id and db_conn:
            preferred_voice = get_student_voice_preference(student_id, db_conn, default=None)

        if synthesize_speech(
            reply,
            bot_audio_path,
            language=language,
            detected_language=detected_language,
            preferred_voice=preferred_voice,
        ):
            bot_audio_url = f"/static/audio/{bot_audio_path.name}"
        timings["speech"] = round((time.perf_counter() - stage) * 1000)

    save_exchange(
        session_id=session_id,
        user_text=display_text,
        bot_text=reply,
        user_audio_url=None,
        bot_audio_url=bot_audio_url,
        emotion=user_emotion,
        db_conn=db_conn,
    )
    timings["total"] = round((time.perf_counter() - started) * 1000)

    return {
        "user_text": display_text,
        "bot_text": reply,
        "user_audio_url": None,
        "bot_audio_url": bot_audio_url,
        "user_emotion": user_emotion,
        "detected_language": detected_language,
        "response_language": language,
        "timing_ms": timings,
    }
