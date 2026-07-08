"""
Agent 8 — Knowledge Extraction Agent
======================================
Uses an LLM to extract structured knowledge items from each semantic chunk.
Produces KnowledgeItem objects that feed directly into QA generation.

Extraction categories
──────────────────────
  fact          biographical or contextual facts
  timeline      dated events (birth, founding, death, speeches)
  achievement   awards, records, firsts, milestones
  quote         direct speech attributed to the person
  project       books, campaigns, inventions, experiments
  organization  institutions, movements, companies the person engaged with
  relationship  family, mentors, colleagues, adversaries
  education     schools, degrees, teachers, formative experiences
  opinion       stated views, philosophy, beliefs
  personality   character traits, habits, described by self or others

LLM routing
────────────
  • OpenAI  — used when openai_api_key is set and llm_provider == "openai"
  • Anthropic — used when anthropic_api_key is set and llm_provider == "anthropic"
  • No key  — agent skips extraction and returns empty list (safe for CI)

Pipeline state changes
──────────────────────
  IN  : state["chunks"]          — Chunk objects from SemanticChunkingAgent
  OUT : state["knowledge_items"] — list[KnowledgeItem]
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import httpx

from config.settings import get_settings
from core.base_agent import BaseAgent
from models.chunk import Chunk
from models.knowledge import KnowledgeCategory, KnowledgeItem
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)
settings = get_settings()

# ── Constants ─────────────────────────────────────────────────────────────────

_MAX_CONCURRENT_LLM = 5   # parallel LLM calls
_LLM_TIMEOUT = 60         # seconds per call

_VALID_CATEGORIES: frozenset[str] = frozenset({
    KnowledgeCategory.FACT,
    KnowledgeCategory.TIMELINE,
    KnowledgeCategory.ACHIEVEMENT,
    KnowledgeCategory.QUOTE,
    KnowledgeCategory.PROJECT,
    KnowledgeCategory.ORGANIZATION,
    KnowledgeCategory.RELATIONSHIP,
    KnowledgeCategory.AWARD,
    KnowledgeCategory.EDUCATION,
    KnowledgeCategory.COMPANY,
    KnowledgeCategory.BOOK,
    KnowledgeCategory.TECHNOLOGY,
    KnowledgeCategory.OPINION,
    KnowledgeCategory.PERSONALITY,
})

# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are a precise knowledge extractor building a structured biography database. "
    "Extract factual, verifiable knowledge items from source text. "
    "Return ONLY valid JSON — no markdown fences, no explanation."
)

_USER_PROMPT_TEMPLATE = """\
Extract all knowledge items about {person_name} from the text below.

For each item output a JSON object with these fields:
  category  — one of: fact | timeline | achievement | quote | project |
               organization | relationship | award | education | company |
               book | technology | opinion | personality
  subject   — 3-6 word topic label (e.g. "birth in Porbandar", "ahimsa philosophy")
  content   — one precise factual sentence. For quotes, use the exact words.
  entities  — JSON array of named entities: people, places, orgs, years
  date      — year or ISO date if known (e.g. "1869", "1869-10-02"), else null

Rules:
- Only extract information that is explicitly stated in the text.
- Do not infer or hallucinate facts not present in the text.
- One item per distinct fact; do not combine multiple facts into one.
- If the text contains a direct quote from {person_name}, always extract it as category "quote".

Source text:
{text}

Return a JSON object with a single key "knowledge_items" containing an array \
(may be empty if no knowledge items found):
{{"knowledge_items": [{{"category": "...", "subject": "...", "content": "...", "entities": [...], "date": "..."}}]}}"""


# ── LLM clients ───────────────────────────────────────────────────────────────

async def _call_openai(
    user_prompt: str,
    cfg: Any,
    http_client: httpx.AsyncClient,
) -> str:
    """Call OpenAI Chat Completions and return the assistant message text."""
    payload = {
        "model": cfg.openai_model,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    resp = await http_client.post(
        "https://api.openai.com/v1/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {cfg.openai_api_key}"},
        timeout=_LLM_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"]


async def _call_anthropic(
    user_prompt: str,
    cfg: Any,
    http_client: httpx.AsyncClient,
) -> str:
    """Call Anthropic Messages API and return the assistant text."""
    payload = {
        "model": cfg.anthropic_model,
        "max_tokens": 4096,
        "system": _SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": user_prompt}],
        "temperature": 0.0,
    }
    resp = await http_client.post(
        "https://api.anthropic.com/v1/messages",
        json=payload,
        headers={
            "x-api-key": cfg.anthropic_api_key,
            "anthropic-version": "2023-06-01",
        },
        timeout=_LLM_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["content"][0]["text"]


async def _call_llm(
    user_prompt: str,
    cfg: Any,
    http_client: httpx.AsyncClient,
) -> str:
    """Route to OpenAI or Anthropic based on settings."""
    if cfg.llm_provider == "anthropic" and cfg.anthropic_api_key:
        return await _call_anthropic(user_prompt, cfg, http_client)
    if cfg.openai_api_key:
        return await _call_openai(user_prompt, cfg, http_client)
    raise RuntimeError(
        "No LLM API key configured. Set OPENAI_API_KEY or ANTHROPIC_API_KEY."
    )


# ── JSON extraction ───────────────────────────────────────────────────────────

# Strip markdown code fences if the model ignores the "no markdown" instruction
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```")


def _parse_llm_response(text: str) -> list[dict[str, Any]]:
    """
    Parse the LLM response into a list of raw item dicts.
    Handles: bare JSON array, JSON object wrapping an array, markdown fences.
    """
    text = text.strip()

    # Strip markdown fences if present
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        logger.debug(f"JSON parse error in LLM response: {exc}")
        return []

    # Some models wrap the array: {"items": [...]} or {"knowledge_items": [...]}
    if isinstance(parsed, dict):
        for key in ("items", "knowledge_items", "results", "data"):
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
        return []

    if isinstance(parsed, list):
        return parsed

    return []


def _validate_item(raw: Any) -> dict[str, Any] | None:
    """
    Validate one raw item dict and normalise its fields.
    Returns None if the item is malformed or missing required fields.
    """
    if not isinstance(raw, dict):
        return None

    category = str(raw.get("category", "")).lower()
    if category not in _VALID_CATEGORIES:
        category = KnowledgeCategory.FACT  # safe default

    subject = str(raw.get("subject", "")).strip()[:200]
    content = str(raw.get("content", "")).strip()
    if not content or len(content) < 10:
        return None

    entities = raw.get("entities", [])
    if not isinstance(entities, list):
        entities = []
    entities = [str(e).strip() for e in entities if str(e).strip()]

    date_raw = raw.get("date")
    date = str(date_raw).strip() if date_raw and str(date_raw).strip() not in ("null", "None", "") else None

    return {
        "category": category,
        "subject": subject or category,
        "content": content,
        "entities": entities,
        "date": date,
    }


# ── Per-chunk extraction ──────────────────────────────────────────────────────

async def _extract_from_chunk(
    chunk: Chunk,
    http_client: httpx.AsyncClient,
    cfg: Any,
) -> list[KnowledgeItem]:
    """
    Call the LLM on one chunk; return validated KnowledgeItem objects.
    Returns empty list on any error (non-fatal).
    """
    prompt = _USER_PROMPT_TEMPLATE.format(
        person_name=chunk.person_name,
        text=chunk.text[:4000],  # guard against oversized chunks
    )
    try:
        raw_text = await _call_llm(prompt, cfg, http_client)
    except Exception as exc:
        logger.warning(f"LLM call failed for chunk {chunk.chunk_id}: {exc}")
        return []

    raw_items = _parse_llm_response(raw_text)
    items: list[KnowledgeItem] = []
    for raw in raw_items:
        validated = _validate_item(raw)
        if validated is None:
            continue
        try:
            item = KnowledgeItem(
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                url=chunk.url,
                person_name=chunk.person_name,
                **validated,
            )
            items.append(item)
        except Exception as exc:
            logger.debug(f"KnowledgeItem construction failed: {exc}")

    return items


# ── KnowledgeExtractionAgent ──────────────────────────────────────────────────

class KnowledgeExtractionAgent(BaseAgent):
    """
    Extracts structured knowledge items from semantic chunks using an LLM.
    Writes state["knowledge_items"] and persists to data/extracted/.
    """

    agent_name = "knowledge_agent"

    def __init__(
        self,
        rate_limiter: DomainRateLimiter | None = None,
        max_concurrent: int = _MAX_CONCURRENT_LLM,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter)
        self._max_concurrent = max_concurrent
        self._cfg = get_settings()

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        chunks: list[Chunk] = state.get("chunks", [])
        person_name: str = state.get("person_name", "")
        existing: list[KnowledgeItem] = list(state.get("knowledge_items", []))

        if not chunks:
            logger.info("[knowledge_agent] No chunks to process")
            return {**state, "knowledge_items": existing}

        # Skip gracefully if no LLM key is configured
        if not self._cfg.openai_api_key and not self._cfg.anthropic_api_key:
            logger.warning(
                "[knowledge_agent] No LLM API key set — skipping extraction. "
                "Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env"
            )
            return {**state, "knowledge_items": existing}

        logger.info(
            f"[knowledge_agent] Extracting knowledge from {len(chunks)} chunks "
            f"(provider: {self._cfg.llm_provider})"
        )

        semaphore = asyncio.Semaphore(self._max_concurrent)
        async with httpx.AsyncClient() as http_client:
            tasks = [
                self._bounded_extract(chunk, http_client, semaphore)
                for chunk in chunks
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        new_items: list[KnowledgeItem] = []
        for r in results:
            if isinstance(r, Exception):
                logger.warning(f"[knowledge_agent] Chunk extraction raised: {r}")
            elif isinstance(r, list):
                new_items.extend(r)

        all_items = existing + new_items
        storage = FileStorage(self._cfg.data_dir)
        await storage.save_knowledge(slugify(person_name), all_items)

        by_category: dict[str, int] = {}
        for item in new_items:
            by_category[item.category] = by_category.get(item.category, 0) + 1

        stats = {
            **state.get("stats", {}),
            "knowledge_items_extracted": len(new_items),
            "knowledge_by_category": by_category,
        }
        logger.info(
            f"[knowledge_agent] Extracted {len(new_items)} items "
            f"from {len(chunks)} chunks | {by_category}"
        )
        return {**state, "knowledge_items": all_items, "stats": stats}

    async def _bounded_extract(
        self,
        chunk: Chunk,
        http_client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
    ) -> list[KnowledgeItem]:
        async with semaphore:
            return await _extract_from_chunk(chunk, http_client, self._cfg)
