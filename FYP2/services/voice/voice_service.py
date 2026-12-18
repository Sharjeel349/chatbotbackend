"""Transcribe uploaded audio and stream the advisor's reply to the app."""

from __future__ import annotations

import io
import json
import logging
import os
import re
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

import torch
from pydub import AudioSegment

from FYP2.core.config import (
    ALLOW_WHISPER_DOWNLOAD, AUDIO_DIR, MODEL_CACHE_DIR, STT_BACKEND, WHISPER_CACHE_DIR, speech_settings,
)
from FYP2.services.analytics.stress_service import get_latest_emotion
from FYP2.services.chatbot import llm_service
from FYP2.services.chatbot.chat_service import finalize_reply, prepare_reply
from FYP2.services.chatbot.intent_service import AdvisorState
from FYP2.services.chatbot.message_service import save_exchange
from FYP2.services.student_service import get_student_voice_preference
from FYP2.services.voice.roman_urdu_service import (
    URDU_LANGUAGE_CODES, clean_and_normalize_roman_urdu, contains_urdu_script, response_language,
)
from FYP2.services.voice.tts_service import synthesize_speech

logger = logging.getLogger(__name__)
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEVICE, COMPUTE_TYPE, WHISPER_MODEL = speech_settings(torch.cuda.is_available())
_stt_lock = threading.Lock()


def _event(event_type: str, **payload: Any) -> dict[str, Any]:
    return {"type": event_type, **payload}


def encode_stream_event(event: dict[str, Any]) -> bytes:
    return (json.dumps(event, ensure_ascii=False, default=str) + "\n").encode("utf-8")


def is_hallucination(text: str) -> bool:
    """Check if Whisper hallucinated repetitive words (e.g. 'ayk ayk ayk...' or 'ایک ایک ایک...')."""
    words = text.strip().split()
    if len(words) >= 4:
        from collections import Counter

        top_word, count = Counter(w.casefold() for w in words).most_common(1)[0]
        if count / len(words) > 0.5:
            return True
        if re.search(r"\b(\w+)(?:\s+\1){3,}\b", text, re.IGNORECASE):
            return True
    return False


def _load_faster_whisper(*, local_only: bool):
    from faster_whisper import WhisperModel
    from faster_whisper.utils import download_model

    model_dir = Path(WHISPER_MODEL).expanduser()
    if not model_dir.is_dir():
        model_dir = Path(download_model(
            WHISPER_MODEL, cache_dir=str(MODEL_CACHE_DIR), local_files_only=local_only
        ))
    # Prevent the library from fetching a separate tokenizer for an incomplete cache.
    for filename in ("model.bin", "tokenizer.json"):
        if not (model_dir / filename).is_file():
            raise FileNotFoundError(f"Missing {filename} in {model_dir}")

    return WhisperModel(
        str(model_dir),
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        cpu_threads=min(4, os.cpu_count() or 2) if DEVICE == "cpu" else 1,
        num_workers=1,
        local_files_only=True,
    )


@lru_cache(maxsize=1)
def get_stt_model():
    """Use an installed model first. Only a missing model may be downloaded."""
    use_faster = STT_BACKEND == "faster-whisper" and (DEVICE != "cuda" or torch.cuda.is_available())
    if use_faster:
        try:
            return "faster-whisper", _load_faster_whisper(local_only=True)
        except FileNotFoundError:
            logger.info("No complete faster-whisper cache. Checking for a local Whisper checkpoint.")
        except Exception as exc:
            use_faster = False
            logger.info("Local faster-whisper unavailable. %s", exc)

    import whisper

    checkpoint = Path(WHISPER_MODEL).expanduser()
    if not checkpoint.is_file():
        name = {"large": "large-v3", "turbo": "large-v3-turbo"}.get(WHISPER_MODEL, WHISPER_MODEL)
        checkpoint = WHISPER_CACHE_DIR / f"{name}.pt"
    if checkpoint.is_file():
        logger.info("Loading local Whisper checkpoint '%s'", checkpoint)
        return "openai-whisper", whisper.load_model(str(checkpoint.resolve()))

    if not ALLOW_WHISPER_DOWNLOAD:
        raise FileNotFoundError(f"Offline speech recognition needs a local model at {checkpoint}")

    logger.info("Whisper model '%s' is missing. Downloading model files.", WHISPER_MODEL)
    if use_faster:
        return "faster-whisper", _load_faster_whisper(local_only=False)
    return "openai-whisper", whisper.load_model(WHISPER_MODEL, download_root=str(WHISPER_CACHE_DIR))


def warm_up_models() -> None:
    """Let the rest of the API start even when voice recognition is unavailable."""
    try:
        get_stt_model()
    except Exception as exc:
        logger.warning("Voice input unavailable. %s", exc)


def _transcribe(audio_path: Path) -> tuple[str, str]:
    with _stt_lock:
        backend, model = get_stt_model()
        initial_prompt = (
            "میرا سی جی پی اے کتنا ہے، رزلٹ، کورسز، فیس، سمسٹر، ایڈوائزر، امتحان، داخلہ، "
            "BIIT, Arid, CGPA, GPA, semester, course, prerequisite, drop, freeze, "
            "unfreeze, withdrawal, probation, cease, attendance, fee, challan, installment, exam, mid-term, final-term"
        )
        if backend == "faster-whisper":
            segments, info = model.transcribe(
                str(audio_path),
                beam_size=1,
                temperature=0,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
                initial_prompt=initial_prompt,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            detected_lang = info.language or "en"
            if is_hallucination(text):
                logger.warning("Detected Whisper repetition hallucination in text: %s", text)
                text = ""
            return text, detected_lang

        result = model.transcribe(
            str(audio_path),
            fp16=False,
            temperature=0,
            beam_size=1,
            condition_on_previous_text=False,
            initial_prompt=initial_prompt,
            verbose=False,
        )
        text = result.get("text", "").strip()
        detected_lang = result.get("language", "en")
        if is_hallucination(text):
            logger.warning("Detected Whisper repetition hallucination in text: %s", text)
            text = ""
        return text, detected_lang


def stream_voice_chat(
    session_id: int, audio_file_bytes: bytes, db_conn, student_id: str
) -> Iterator[dict[str, Any]]:
    started = time.perf_counter()
    timings: dict[str, int] = {}
    unique_id = uuid.uuid4().hex
    user_audio_path = AUDIO_DIR / f"user_{unique_id}.wav"
    bot_audio_path = AUDIO_DIR / f"bot_{unique_id}.wav"
    user_audio_url = f"/static/audio/{user_audio_path.name}"
    bot_audio_url: str | None = f"/static/audio/{bot_audio_path.name}"

    try:
        stage = time.perf_counter()
        yield _event("status", message="Preparing your voice...")
        audio = AudioSegment.from_file(io.BytesIO(audio_file_bytes))
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(user_audio_path, format="wav").close()
        timings["audio_conversion"] = round((time.perf_counter() - stage) * 1000)

        stage = time.perf_counter()
        yield _event("status", message="Understanding your voice...")
        user_text, detected_language = _transcribe(user_audio_path)
        raw_user_text = user_text

        if contains_urdu_script(user_text) or detected_language in URDU_LANGUAGE_CODES or response_language(detected_language, user_text) == "roman_urdu":
            detected_language = "ur"

        timings["transcription"] = round((time.perf_counter() - stage) * 1000)

        if not user_text or is_hallucination(user_text):
            raw_user_text = "[No speech detected]"
            display_text = "[No speech detected]"
        else:
            display_text = clean_and_normalize_roman_urdu(raw_user_text) if contains_urdu_script(raw_user_text) else raw_user_text

        language = response_language(detected_language, display_text)
        yield _event(
            "transcript",
            text=display_text,
            detected_language=detected_language,
            response_language=language,
        )

        emotion = "Neutral"
        if raw_user_text == "[No speech detected]":
            reply = (
                "Mujhe aap ki awaaz saaf sunai nahi di, dobara bol dein."
                if language == "roman_urdu"
                else "I could not hear you clearly. Please try again."
            )
        else:
            stage = time.perf_counter()
            yield _event("status", message="Analyzing query with academic advisor graph...")
            emotion = get_latest_emotion(db_conn, session_id=session_id)

            graph_state: AdvisorState = {
                "query": raw_user_text,
                "language": language,
                "detected_language": detected_language,
                "emotion": emotion,
                "student_id": student_id,
                "session_id": session_id,
                "db_conn": db_conn,
            }

            reply, prompt, model = prepare_reply(graph_state, timings, stage)

            yield _event("reply_start", response_language=language)
            if reply:
                yield _event("token", text=reply)
            elif prompt and model:
                stage = time.perf_counter()
                chunks: list[str] = []
                script_violation = False
                try:
                    for token in llm_service.stream_llm_reply(prompt, model):
                        chunks.append(token)
                        if language == "roman_urdu" and contains_urdu_script(token):
                            script_violation = True
                        elif not script_violation:
                            yield _event("token", text=token)
                    reply = llm_service.clean_model_reply("".join(chunks).strip(), language)
                except Exception:
                    logger.exception("Ollama generation failed")
                    reply = (
                        "AI model abhi available nahi hai, thori dair baad dobara koshish karein."
                        if language == "roman_urdu"
                        else "The AI model is unavailable. Please try again shortly."
                    )
                    yield _event("token", text=reply)
                timings["generation"] = round((time.perf_counter() - stage) * 1000)

            reply = finalize_reply(reply, language)

        yield _event("reply_complete", text=reply)

        stage = time.perf_counter()
        yield _event("status", message="Preparing the audio reply...")

        # Fetch student's preferred voice from database
        preferred_voice = None
        if student_id and db_conn:
            preferred_voice = get_student_voice_preference(student_id, db_conn, default=None)

        if not synthesize_speech(
            reply,
            bot_audio_path,
            language=language,
            detected_language=detected_language,
            preferred_voice=preferred_voice,
        ):
            bot_audio_url = None
        timings["speech"] = round((time.perf_counter() - stage) * 1000)

        save_exchange(
            session_id=session_id,
            user_text=user_text,
            bot_text=reply,
            user_audio_url=user_audio_url,
            bot_audio_url=bot_audio_url,
            emotion=emotion,
            db_conn=db_conn,
        )
        timings["total"] = round((time.perf_counter() - started) * 1000)

        yield _event(
            "complete",
            data={
                "user_text": user_text,
                "bot_text": reply,
                "user_audio_url": user_audio_url,
                "bot_audio_url": bot_audio_url,
                "user_emotion": emotion,
                "detected_language": detected_language,
                "response_language": language,
                "timing_ms": timings,
            },
        )
    except Exception:
        logger.exception("Voice processing failed")
        yield _event(
            "error",
            message="Voice processing failed. Please try again.",
        )


def process_voice_chat(
    session_id: int, audio_file_bytes: bytes, db_conn, student_id: str
) -> dict[str, Any]:
    """Compatibility wrapper for clients that still expect one JSON response."""
    for event in stream_voice_chat(session_id, audio_file_bytes, db_conn, student_id):
        if event["type"] == "error":
            raise RuntimeError(event["message"])
        if event["type"] == "complete":
            return event["data"]
    raise RuntimeError("Voice processing ended without a response")
