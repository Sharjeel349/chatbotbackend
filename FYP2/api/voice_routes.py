import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse

from FYP2.core.config import BASE_DIR
from FYP2.models.voice_models import VoiceListResponse, VoiceTestRequest, VoiceTestResponse
from FYP2.services.voice import tts_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/voices", tags=["Voices"])


@router.get("", response_model=VoiceListResponse)
def get_available_voices():
    """
    Get the complete list of available system voices for text-to-speech.
    Includes recommended voices (e.g. Lekha for Roman Urdu/Hindi, Rishi for South Asian English,
    Samantha for US English, Daniel for UK English), categorized and tagged with gender & locale.
    """
    try:
        return tts_service.get_available_voices_response()
    except Exception as exc:
        logger.exception("Error getting voices: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/preview")
async def preview_voice_audio(
    voice: str = Query("Lekha", description="Voice identifier or name (e.g., Lekha, Samantha, Daniel, Rishi)"),
    text: Optional[str] = Query(None, description="Optional custom text. Defaults to the University Advisor intro."),
):
    """
    Stream or download the audio preview directly as audio/wav.
    Ideal for frontend usage with HTML5 <audio> tag or `new Audio(url).play()`.
    """
    try:
        file_path, _, _ = await run_in_threadpool(
            tts_service.synthesize_sample,
            voice,
            text,
        )
        return FileResponse(
            path=file_path,
            media_type="audio/wav",
            filename=file_path.name,
            headers={
                "Cache-Control": "public, max-age=86400",
                "Accept-Ranges": "bytes",
            },
        )
    except Exception as exc:
        logger.exception("Error generating audio preview for voice '%s': %s", voice, exc)
        raise HTTPException(status_code=500, detail=f"Audio generation failed: {exc}")


@router.post("/test", response_model=VoiceTestResponse)
async def test_voice(request: VoiceTestRequest):
    """
    Generate and return audio URL and metadata for testing a specific voice.
    Returns JSON containing the static audio URL, voice name, and timing information.
    """
    try:
        _, audio_url, duration_ms = await run_in_threadpool(
            tts_service.synthesize_sample,
            request.voice,
            request.text,
        )
        return VoiceTestResponse(
            status="success",
            voice=request.voice,
            text=request.text or tts_service.DEFAULT_SAMPLE_TEXT,
            audio_url=audio_url,
            duration_ms=duration_ms,
        )
    except Exception as exc:
        logger.exception("Error testing voice '%s': %s", request.voice, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/tester", response_model=None, response_class=HTMLResponse)
def get_voice_tester_ui():
    """
    Interactive web UI to test and audition all available voices with one click.
    """
    page = BASE_DIR / "static" / "voice_tester.html"
    return HTMLResponse(content=page.read_text(encoding="utf-8"))
