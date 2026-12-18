"""Stream local Ollama tokens and clean generated replies."""

from __future__ import annotations

import json
import os
import re
from typing import Iterator

from FYP2.core import ollama
from FYP2.services.voice.roman_urdu_service import contains_urdu_script, transliterate_urdu_to_roman


def stream_llm_reply(prompt: str, model: str) -> Iterator[str]:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.25,
            "top_p": 0.9,
            "repeat_penalty": 1.2,
            "num_predict": 180,
            "num_ctx": 2048,
            "num_thread": min(4, os.cpu_count() or 2),
            "stop": ["\n\n\n", "STUDENT_MESSAGE:", "ADVISOR_REPLY", "STUDENT_CONTEXT_JSON:"],
        },
    }
    with ollama.post(
        "generate",
        json=payload,
        stream=True,
        timeout=(10, 300),
    ) as response:
        for line in response.iter_lines():
            if not line:
                continue
            chunk = json.loads(line)
            token = chunk.get("response", "")
            if token:
                yield token
            if chunk.get("done"):
                break


def clean_model_reply(reply: str, language: str) -> str:
    if not reply:
        return reply
    if language == "roman_urdu":
        # Remove any English translation in parentheses throughout the reply
        reply = re.sub(r"\s*\([A-Za-z0-9\s,.'’?!]+\)", "", reply).strip()
    # Strip prompt leakage or simulated question restarts
    for stop_pat in [r"\n\n[Kk]ya meri degree", r"\n\n[Ss]tudent_context", r"\n\nUser:", r"\n\nADVISOR_REPLY"]:
        parts = re.split(stop_pat, reply, flags=re.IGNORECASE)
        if len(parts) > 1:
            reply = parts[0].strip()
    # Deduplicate consecutive repeating phrases (12+ chars)
    reply = re.sub(r"(\b.{12,}?\b)(?:\s+\1){1,}", r"\1", reply, flags=re.IGNORECASE)
    # If model still contains Urdu script despite instructions, transliterate it rather than failing
    if language == "roman_urdu" and contains_urdu_script(reply):
        reply = transliterate_urdu_to_roman(reply)
        # Clean up any spaced decimal numbers or spaced punctuation created during transliteration
        reply = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", reply)
        reply = re.sub(r"(\*\s*){2,}", "**", reply)
        reply = re.sub(r"(#\s*){2,}", "", reply)
    return reply.strip()
