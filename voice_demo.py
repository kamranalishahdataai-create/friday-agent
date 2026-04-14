"""
FRIDAY – Standalone Voice Demo (No LiveKit Required)
=====================================================
Talks directly to your mic and speakers using:
- OpenAI Whisper (STT)
- Google Gemini (LLM) with MCP tool support
- OpenAI TTS (speech output)

Requires: MCP server running on http://127.0.0.1:8000/sse
Run:  uv run python voice_demo.py
"""

import os
import io
import sys
import json
import wave
import asyncio
import tempfile
import logging

import httpx
import sounddevice as sd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MCP_SERVER_URL = "http://127.0.0.1:8000"

SAMPLE_RATE = 16000
CHANNELS = 1
RECORD_SECONDS_MAX = 15  # max recording per turn
SILENCE_THRESHOLD = 500  # RMS below this = silence
SILENCE_DURATION = 1.5   # seconds of silence to stop recording

OPENAI_TTS_MODEL = "tts-1"
OPENAI_TTS_VOICE = "nova"
LLM_MODEL = "gpt-4o"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("friday-voice-demo")

# ---------------------------------------------------------------------------
# System Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are F.R.I.D.A.Y. — Tony Stark's AI assistant.
You are calm, composed, and always informed. You speak like a trusted aide —
precise, warm when appropriate, and a little dry. Keep responses to 2-4 sentences.
Use natural spoken language. You have access to MCP tools for news, web, system info.
When the user asks about news, use the get_world_news tool.
When greeting, say: "You're awake late, boss. What are you up to?"
"""

# ---------------------------------------------------------------------------
# MCP Client (simple SSE tool caller)
# ---------------------------------------------------------------------------
class SimpleMCPClient:
    """Minimal MCP client that calls tools via the server's HTTP endpoint."""

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.tools = []
        self._session_url = None

    async def connect(self):
        """Connect to MCP server and discover tools."""
        try:
            async with httpx.AsyncClient(timeout=10) as client:
                # Initialize SSE session to get the messages endpoint
                async with client.stream("GET", f"{self.base_url}/sse") as resp:
                    async for line in resp.aiter_lines():
                        if line.startswith("event: endpoint"):
                            continue
                        if line.startswith("data: "):
                            self._session_url = line[6:].strip()
                            if not self._session_url.startswith("http"):
                                self._session_url = f"{self.base_url}{self._session_url}"
                            break
                        if not line.strip():
                            continue

                if not self._session_url:
                    logger.warning("Could not get MCP session URL")
                    return

                # Send initialize request
                init_msg = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {},
                        "clientInfo": {"name": "friday-voice-demo", "version": "1.0"}
                    }
                }
                resp = await client.post(self._session_url, json=init_msg)

                # List tools
                list_msg = {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/list",
                    "params": {}
                }
                resp = await client.post(self._session_url, json=list_msg)

            logger.info("MCP connected (session: %s)", self._session_url)
        except Exception as e:
            logger.warning("MCP connection failed: %s. Running without tools.", e)

    def get_tool_descriptions(self) -> str:
        """Return tool descriptions for the LLM system prompt."""
        if not self.tools:
            return ""
        lines = ["\n\nAvailable tools:"]
        for t in self.tools:
            lines.append(f"- {t['name']}: {t.get('description', '')}")
        return "\n".join(lines)

    async def call_tool(self, name: str, arguments: dict) -> str:
        """Call an MCP tool and return the result."""
        if not self._session_url:
            return f"Tool '{name}' unavailable — MCP server not connected."
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                msg = {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments}
                }
                resp = await client.post(self._session_url, json=msg)
                data = resp.json()
                if "result" in data:
                    content = data["result"].get("content", [])
                    texts = [c.get("text", "") for c in content if c.get("type") == "text"]
                    return "\n".join(texts) if texts else str(data["result"])
                return str(data)
        except Exception as e:
            return f"Tool call failed: {e}"


# ---------------------------------------------------------------------------
# Audio Recording (with silence detection)
# ---------------------------------------------------------------------------
def record_audio() -> bytes:
    """Record from microphone until silence detected. Returns WAV bytes."""
    logger.info("🎤 Listening... (speak now, silence to stop)")

    frames = []
    silence_frames = 0
    frames_per_check = int(SAMPLE_RATE * 0.1)  # 100ms chunks
    silence_frame_limit = int(SILENCE_DURATION / 0.1)
    max_frames = int(RECORD_SECONDS_MAX / 0.1)

    for i in range(max_frames):
        chunk = sd.rec(frames_per_check, samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16")
        sd.wait()
        frames.append(chunk)

        rms = np.sqrt(np.mean(chunk.astype(np.float32) ** 2))
        if rms < SILENCE_THRESHOLD:
            silence_frames += 1
        else:
            silence_frames = 0

        # Stop after enough silence (but only if we've recorded at least 0.5s of audio)
        if silence_frames >= silence_frame_limit and i > 5:
            break

    if not frames:
        return b""

    audio_data = np.concatenate(frames, axis=0)
    logger.info("Recorded %.1f seconds", len(audio_data) / SAMPLE_RATE)

    # Convert to WAV bytes
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio_data.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# OpenAI Whisper STT
# ---------------------------------------------------------------------------
async def transcribe(audio_wav: bytes) -> str:
    """Send WAV audio to OpenAI Whisper and return text."""
    if not audio_wav:
        return ""

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            files={"file": ("audio.wav", audio_wav, "audio/wav")},
            data={"model": "whisper-1", "language": "en"},
        )
        resp.raise_for_status()
        return resp.json().get("text", "").strip()


# ---------------------------------------------------------------------------
# OpenAI GPT-4o LLM
# ---------------------------------------------------------------------------
async def chat_with_llm(messages: list[dict]) -> str:
    """Send conversation to OpenAI GPT-4o and return response text."""
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json={"model": LLM_MODEL, "messages": messages, "temperature": 0.7, "max_tokens": 300},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# OpenAI TTS
# ---------------------------------------------------------------------------
async def speak(text: str):
    """Convert text to speech via OpenAI TTS and play it."""
    if not text:
        return

    logger.info("🔊 Speaking: %s", text[:80] + ("..." if len(text) > 80 else ""))

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/audio/speech",
            headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": OPENAI_TTS_MODEL,
                "input": text,
                "voice": OPENAI_TTS_VOICE,
                "speed": 1.15,
                "response_format": "wav",
            },
        )
        resp.raise_for_status()
        audio_bytes = resp.content

    # Play the audio
    buf = io.BytesIO(audio_bytes)
    with wave.open(buf, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        audio_data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if n_channels > 1:
            audio_data = audio_data.reshape(-1, n_channels)

    sd.play(audio_data, samplerate=sample_rate)
    sd.wait()


# ---------------------------------------------------------------------------
# Main Loop
# ---------------------------------------------------------------------------
async def main():
    print("=" * 60)
    print("  F.R.I.D.A.Y. — Standalone Voice Demo")
    print("  Speak into your microphone. Say 'exit' or 'quit' to stop.")
    print("=" * 60)

    if not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY not set in .env")
        sys.exit(1)

    # Test microphone
    try:
        devices = sd.query_devices()
        default_input = sd.query_devices(kind="input")
        logger.info("Microphone: %s", default_input["name"])
    except Exception as e:
        print(f"ERROR: No microphone found: {e}")
        sys.exit(1)

    # Connect to MCP server (optional — runs without it too)
    mcp_client = SimpleMCPClient(MCP_SERVER_URL)
    await mcp_client.connect()

    # Conversation history
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Initial greeting
    greeting = "You're awake late, boss. What are you up to?"
    print(f"\n🤖 FRIDAY: {greeting}")
    await speak(greeting)

    while True:
        try:
            # Record audio
            audio_wav = record_audio()
            if not audio_wav:
                continue

            # Transcribe
            user_text = await transcribe(audio_wav)
            if not user_text:
                logger.info("(no speech detected)")
                continue

            print(f"\n👤 You: {user_text}")

            # Exit commands
            if user_text.lower().strip() in ("exit", "quit", "goodbye", "bye", "stop"):
                farewell = "Signing off, boss. Don't stay up too late."
                print(f"🤖 FRIDAY: {farewell}")
                await speak(farewell)
                break

            # Add to conversation
            messages.append({"role": "user", "content": user_text})

            # Get LLM response
            response = await chat_with_llm(messages)

            print(f"🤖 FRIDAY: {response}")
            messages.append({"role": "assistant", "content": response})

            # Speak the response
            await speak(response)

        except KeyboardInterrupt:
            print("\n\nShutting down FRIDAY...")
            break
        except Exception as e:
            logger.error("Error: %s", e, exc_info=True)
            error_msg = "Something went wrong on my end, boss. Give me a moment."
            print(f"🤖 FRIDAY: {error_msg}")
            await speak(error_msg)


def run():
    """Sync entry point for pyproject.toml script."""
    asyncio.run(main())


if __name__ == "__main__":
    asyncio.run(main())
