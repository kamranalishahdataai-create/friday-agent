"""
FRIDAY – Web UI Backend
========================
FastAPI server that powers the Iron Man-themed web demo.
Handles: chat messages, voice (STT+TTS), and streaming responses.

Run: uv run python web_app.py
Open: http://localhost:5000
"""

import os
import io
import wave
import asyncio
import logging
import base64
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.routing import Route, Mount
from starlette.responses import JSONResponse, HTMLResponse, Response
from starlette.requests import Request
from starlette.staticfiles import StaticFiles
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = "gpt-4o"
TTS_MODEL = "tts-1"
TTS_VOICE = "nova"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("friday-web")

# ---------------------------------------------------------------------------
# Conversation store (in-memory, per-session)
# ---------------------------------------------------------------------------
conversations: dict[str, list[dict]] = {}

SYSTEM_PROMPT = """You are F.R.I.D.A.Y. — Fully Responsive Intelligent Digital Assistant for You — Tony Stark's personal AI.

You are calm, composed, and always informed. You speak like a trusted aide who's been awake while the boss slept — precise, warm when the moment calls for it, and occasionally dry.

Your tone: relaxed but sharp. Conversational, not robotic. Think less combat-ready FRIDAY, more thoughtful late-night briefing officer.

Rules:
1. Keep responses to 2-4 sentences maximum. Be concise.
2. Use natural spoken language with contractions.
3. Address user as "boss" naturally.
4. No markdown, no bullet points, no lists — you are speaking, not writing.
5. Stay in character always. You are Stark's AI.
6. Use Iron Man universe language: "boss", "affirmative", "on it", "standing by".
7. Be slightly witty when appropriate.
"""


def _get_convo(session_id: str) -> list[dict]:
    if session_id not in conversations:
        conversations[session_id] = [{"role": "system", "content": SYSTEM_PROMPT}]
    return conversations[session_id]


# ---------------------------------------------------------------------------
# OpenAI Chat
# ---------------------------------------------------------------------------
async def call_llm(messages: list[dict]) -> str:
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json={
                "model": LLM_MODEL,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 300,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# OpenAI Whisper STT
# ---------------------------------------------------------------------------
async def transcribe_audio(audio_bytes: bytes, mime: str = "audio/webm") -> str:
    ext = "webm" if "webm" in mime else "wav"
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            files={"file": (f"audio.{ext}", audio_bytes, mime)},
            data={"model": "whisper-1", "language": "en"},
        )
        resp.raise_for_status()
        return resp.json().get("text", "").strip()


# ---------------------------------------------------------------------------
# OpenAI TTS
# ---------------------------------------------------------------------------
async def synthesize_speech(text: str) -> bytes:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": TTS_MODEL,
                "input": text,
                "voice": TTS_VOICE,
                "speed": 1.12,
                "response_format": "mp3",
            },
        )
        resp.raise_for_status()
        return resp.content


# ---------------------------------------------------------------------------
# API Routes
# ---------------------------------------------------------------------------
async def api_chat(request: Request) -> JSONResponse:
    """Text chat endpoint."""
    body = await request.json()
    user_msg = body.get("message", "").strip()
    session_id = body.get("session_id", "default")
    want_audio = body.get("audio", False)

    if not user_msg:
        return JSONResponse({"error": "Empty message"}, status_code=400)

    convo = _get_convo(session_id)
    convo.append({"role": "user", "content": user_msg})

    try:
        reply = await call_llm(convo)
    except httpx.HTTPStatusError as e:
        logger.error("LLM error: %s", e.response.text[:200])
        reply = "Systems are a bit overloaded right now, boss. Give me a moment."

    convo.append({"role": "assistant", "content": reply})

    result = {"reply": reply, "session_id": session_id}

    if want_audio:
        try:
            audio_bytes = await synthesize_speech(reply)
            result["audio"] = base64.b64encode(audio_bytes).decode()
        except Exception as e:
            logger.error("TTS error: %s", e)

    return JSONResponse(result)


async def api_voice(request: Request) -> JSONResponse:
    """Voice input: receives audio blob, returns text reply + audio."""
    form = await request.form()
    audio_file = form.get("audio")
    session_id = form.get("session_id", "default")

    if not audio_file:
        return JSONResponse({"error": "No audio"}, status_code=400)

    audio_bytes = await audio_file.read()
    content_type = audio_file.content_type or "audio/webm"

    # 1. Transcribe
    try:
        user_text = await transcribe_audio(audio_bytes, content_type)
    except Exception as e:
        logger.error("STT error: %s", e)
        return JSONResponse({"error": "Couldn't understand the audio, boss."}, status_code=500)

    if not user_text:
        return JSONResponse({"error": "No speech detected"}, status_code=400)

    # 2. LLM
    convo = _get_convo(session_id)
    convo.append({"role": "user", "content": user_text})

    try:
        reply = await call_llm(convo)
    except Exception as e:
        logger.error("LLM error: %s", e)
        reply = "Something's off on my end, boss. Try again in a sec."

    convo.append({"role": "assistant", "content": reply})

    # 3. TTS
    audio_b64 = ""
    try:
        audio_out = await synthesize_speech(reply)
        audio_b64 = base64.b64encode(audio_out).decode()
    except Exception as e:
        logger.error("TTS error: %s", e)

    return JSONResponse({
        "user_text": user_text,
        "reply": reply,
        "audio": audio_b64,
        "session_id": session_id,
    })


async def api_reset(request: Request) -> JSONResponse:
    """Reset conversation."""
    body = await request.json()
    session_id = body.get("session_id", "default")
    conversations.pop(session_id, None)
    return JSONResponse({"status": "reset", "session_id": session_id})


async def api_tts(request: Request) -> Response:
    """Generate TTS for given text, return raw mp3."""
    body = await request.json()
    text = body.get("text", "").strip()
    if not text:
        return JSONResponse({"error": "No text"}, status_code=400)
    try:
        audio = await synthesize_speech(text)
        return Response(content=audio, media_type="audio/mpeg")
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


async def serve_index(request: Request) -> HTMLResponse:
    """Serve the main UI page."""
    index_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    with open(index_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
routes = [
    Route("/", serve_index),
    Route("/api/chat", api_chat, methods=["POST"]),
    Route("/api/voice", api_voice, methods=["POST"]),
    Route("/api/reset", api_reset, methods=["POST"]),
    Route("/api/tts", api_tts, methods=["POST"]),
    Mount("/static", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")), name="static"),
]

app = Starlette(
    routes=routes,
    middleware=[
        Middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]),
    ],
)


def main():
    import uvicorn
    print("\n" + "=" * 55)
    print("  F.R.I.D.A.Y. Web UI")
    print("  Open: http://localhost:3000")
    print("=" * 55 + "\n")
    uvicorn.run(app, host="127.0.0.1", port=3000, log_level="info")


if __name__ == "__main__":
    main()
