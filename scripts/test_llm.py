"""Quick diagnostic: tests one LLM call and prints the raw response."""
import asyncio
import sys
import os

# run from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import httpx
from config.settings import get_settings

cfg = get_settings()

TEST_TEXT = (
    "Mohandas Karamchand Gandhi was born on 2 October 1869 in Porbandar, India. "
    "He led India to independence through nonviolent civil disobedience. "
    "He famously said: 'Be the change you wish to see in the world.' "
    "He was assassinated on 30 January 1948."
)

PROMPT = f"""\
Extract all knowledge items about Mahatma Gandhi from the text below.

For each item output a JSON object with these fields:
  category  — one of: fact | timeline | achievement | quote | project |
               organization | relationship | award | education | company |
               book | technology | opinion | personality
  subject   — 3-6 word topic label
  content   — one precise factual sentence
  entities  — JSON array of named entities
  date      — year or ISO date if known, else null

Source text:
{TEST_TEXT}

Return a JSON object with a single key "knowledge_items" containing an array:
{{"knowledge_items": [{{"category": "...", "subject": "...", "content": "...", "entities": [...], "date": "..."}}]}}"""

SYSTEM = (
    "You are a precise knowledge extractor building a structured biography database. "
    "Extract factual, verifiable knowledge items from source text. "
    "Return ONLY valid JSON — no markdown fences, no explanation."
)


async def test_openai():
    print(f"Provider : openai")
    print(f"Model    : {cfg.openai_model}")
    print(f"Key set  : {'yes' if cfg.openai_api_key else 'NO - missing!'}")
    if not cfg.openai_api_key:
        return

    payload = {
        "model": cfg.openai_model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": PROMPT},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {cfg.openai_api_key}"},
        )
    print(f"Status   : {resp.status_code}")
    if resp.status_code != 200:
        print(f"Error    : {resp.text}")
        return
    text = resp.json()["choices"][0]["message"]["content"]
    print(f"Response :\n{text}")


async def test_anthropic():
    print(f"Provider : anthropic")
    print(f"Model    : {cfg.anthropic_model}")
    print(f"Key set  : {'yes' if cfg.anthropic_api_key else 'NO - missing!'}")
    if not cfg.anthropic_api_key:
        return

    payload = {
        "model": cfg.anthropic_model,
        "max_tokens": 1024,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0.0,
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.anthropic.com/v1/messages",
            json=payload,
            headers={
                "x-api-key": cfg.anthropic_api_key,
                "anthropic-version": "2023-06-01",
            },
        )
    print(f"Status   : {resp.status_code}")
    if resp.status_code != 200:
        print(f"Error    : {resp.text}")
        return
    text = resp.json()["content"][0]["text"]
    print(f"Response :\n{text}")


if __name__ == "__main__":
    provider = cfg.llm_provider
    print(f"\n=== Testing LLM ({provider}) ===\n")
    if provider == "anthropic":
        asyncio.run(test_anthropic())
    else:
        asyncio.run(test_openai())
