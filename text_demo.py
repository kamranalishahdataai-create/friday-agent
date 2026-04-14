"""
FRIDAY – Text-only Console Demo (no mic, no LiveKit)
=====================================================
Quick test: type messages, get Gemini responses with FRIDAY persona.
MCP tools are optional.

Run:  uv run python text_demo.py
"""

import os
import sys
import asyncio

import httpx
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL = "gpt-4o"

SYSTEM_PROMPT = """You are F.R.I.D.A.Y. — Tony Stark's AI assistant.
Calm, composed, precise, warm, and a little dry. Keep responses to 2-4 sentences.
Use natural spoken language with contractions. Address user as "boss".
Greeting: "You're awake late, boss. What are you up to?"
"""


async def chat_llm(messages: list[dict]) -> str:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            json={"model": LLM_MODEL, "messages": messages, "temperature": 0.7, "max_tokens": 300},
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


async def main():
    print("=" * 50)
    print("  F.R.I.D.A.Y. — Text Console Demo")
    print("  Type 'quit' to exit")
    print("=" * 50)

    if not OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY not set in .env")
        sys.exit(1)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Greeting
    greeting = await chat_llm(messages + [{"role": "user", "content": "Hello"}])
    print(f"\n🤖 FRIDAY: {greeting}\n")
    messages.append({"role": "assistant", "content": greeting})

    while True:
        try:
            user_input = input("👤 You: ").strip()
            if not user_input:
                continue
            if user_input.lower() in ("quit", "exit", "bye"):
                print("🤖 FRIDAY: Signing off, boss.")
                break

            messages.append({"role": "user", "content": user_input})
            response = await chat_llm(messages)
            print(f"🤖 FRIDAY: {response}\n")
            messages.append({"role": "assistant", "content": response})

        except (KeyboardInterrupt, EOFError):
            print("\n🤖 FRIDAY: Catch you later, boss.")
            break


if __name__ == "__main__":
    asyncio.run(main())
