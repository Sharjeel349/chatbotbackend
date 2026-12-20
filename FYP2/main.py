import asyncio
import logging
from contextlib import asynccontextmanager, suppress
import sys
from pathlib import Path

# Ensure the root project directory is on sys.path so FYP2 can be imported directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.concurrency import run_in_threadpool
import uvicorn

from FYP2.core.config import BASE_DIR
from FYP2.api import (
    auth_routes, chat_routes, docs_routes, eeg_routes, notification_routes,
    policy_routes, psychiatrist_routes, student_routes, teacher_routes, voice_routes,
)
from FYP2.scripts.backfill_message_topics import backfill_message_topics
from FYP2.services.analytics.advice_service import run_advice_worker
from FYP2.services.voice import tts_service, voice_service


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


async def refresh_topics_weekly():
    # Keep scikit-learn's OpenMP runtime out of the PyTorch voice process.
    while True:
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "FYP2.scripts.discover_topics", cwd=PROJECT_ROOT
        )
        try:
            if await process.wait():
                logging.warning("Topic discovery failed. Existing labels are still available.")
        finally:
            if process.returncode is None:
                process.terminate()
                await process.wait()
        await asyncio.sleep(7 * 24 * 60 * 60)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await run_in_threadpool(backfill_message_topics)
    await run_in_threadpool(voice_service.warm_up_models)
    await run_in_threadpool(tts_service.prewarm_default_voices)
    workers = [asyncio.create_task(refresh_topics_weekly()), asyncio.create_task(run_advice_worker())]
    try:
        yield
    finally:
        for worker in workers:
            worker.cancel()
        for worker in workers:
            with suppress(asyncio.CancelledError):
                await worker


app = FastAPI(title="University AI Advisor API", lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_route("/docs", docs_routes.swagger_ui_html, include_in_schema=False)
app.add_route("/docs/oauth2-redirect", docs_routes.swagger_ui_redirect, include_in_schema=False)
app.add_route("/redoc", docs_routes.redoc_html, include_in_schema=False)
app.mount(
    "/api/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)

# Register routes
app.include_router(auth_routes.router)
app.include_router(policy_routes.router)
app.include_router(student_routes.router)
app.include_router(teacher_routes.router)
app.include_router(chat_routes.router)
app.include_router(voice_routes.router)
app.include_router(eeg_routes.router)
app.include_router(notification_routes.router)
app.include_router(psychiatrist_routes.router)


@app.get("/")
def read_root():
    return {"message": "Academic API is running. Go to /docs to test endpoints."}

if __name__ == "__main__":
    uvicorn.run("FYP2.main:app", host="0.0.0.0", port=8000, reload=True)
