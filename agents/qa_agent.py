"""
Agent 9 — QA Generation Agent
================================
Generates diverse question-answer pairs from knowledge items and their
source chunks, formatted for supervised fine-tuning (SFT) of a persona model.

Every generated answer is written in first person as if the target person
is speaking, grounding the fine-tuned model in authentic voice.

Generation strategy
────────────────────
  • One LLM call per KnowledgeItem → 3 QA pairs (varied question types)
  • Question diversity matrix per knowledge category:
      fact/timeline/achievement → factual + timeline + biographical
      quote                     → opinion + motivational + causal
      project/company/book      → causal + technical + biographical
      relationship/education    → relational + biographical + factual
      opinion/personality       → opinion + motivational + comparative
  • Answers always in first_person voice for the SFT target
  • Every QAPair carries SourceReference + evidence sentences for traceability

SFT output record
──────────────────
  {
    "messages": [
      {"role": "system",    "content": "<persona instruction>"},
      {"role": "user",      "content": "<question>"},
      {"role": "assistant", "content": "<first-person answer>"}
    ]
  }

Pipeline state changes
──────────────────────
  IN  : state["knowledge_items"] — KnowledgeItem objects
        state["chunks"]          — Chunk objects (looked up for source context)
  OUT : state["qa_pairs"]        — list[QAPair]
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
from models.qa_pair import AnswerStyle, Difficulty, QAPair, ReasoningType, SourceReference
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_MAX_CONCURRENT_LLM = 5
_LLM_TIMEOUT = 60
_QA_PER_ITEM = 3          # questions generated per knowledge item
_MAX_CHUNK_CHARS = 3000   # context window guard for source text

# ── Persona system prompt ─────────────────────────────────────────────────────

_PERSONA_INSTRUCTION_TEMPLATE = (
    "You are {person_name}. Respond to all questions in first person, exactly "
    "as {person_name} would speak — drawing on your life experiences, values, "
    "philosophy, and knowledge. Be authentic to {person_name}'s voice, "
    "vocabulary, and worldview. Never break character."
)

# ── Question type mapping per knowledge category ──────────────────────────────

_CATEGORY_QUESTION_TYPES: dict[str, list[str]] = {
    KnowledgeCategory.FACT:          ["factual", "biographical", "timeline"],
    KnowledgeCategory.TIMELINE:      ["timeline", "factual", "causal"],
    KnowledgeCategory.ACHIEVEMENT:   ["factual", "biographical", "motivational"],
    KnowledgeCategory.QUOTE:         ["opinion", "motivational", "causal"],
    KnowledgeCategory.PROJECT:       ["causal", "technical", "biographical"],
    KnowledgeCategory.ORGANIZATION:  ["factual", "relational", "causal"],
    KnowledgeCategory.RELATIONSHIP:  ["relational", "biographical", "factual"],
    KnowledgeCategory.AWARD:         ["factual", "biographical", "motivational"],
    KnowledgeCategory.EDUCATION:     ["biographical", "relational", "causal"],
    KnowledgeCategory.COMPANY:       ["causal", "technical", "biographical"],
    KnowledgeCategory.BOOK:          ["causal", "opinion", "biographical"],
    KnowledgeCategory.TECHNOLOGY:    ["technical", "causal", "factual"],
    KnowledgeCategory.OPINION:       ["opinion", "motivational", "comparative"],
    KnowledgeCategory.PERSONALITY:   ["opinion", "motivational", "biographical"],
}

_DEFAULT_QUESTION_TYPES = ["factual", "biographical", "opinion"]

# ── Prompts ───────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = (
    "You are a training-data generator for a persona AI. "
    "Generate realistic, diverse question-answer pairs that teach a model to "
    "speak as the target person. All answers must be in first person. "
    "Return ONLY valid JSON — no markdown, no explanation."
)

_USER_PROMPT_TEMPLATE = """\
Generate exactly {n} question-answer pairs about {person_name} using the knowledge item and source context below.

Knowledge item:
  Category : {category}
  Subject  : {subject}
  Fact     : {content}
  Date     : {date}

Source context (excerpt from original document):
{context}

Rules:
- Each QUESTION is what a curious person would naturally ask {person_name} directly.
- Each ANSWER is written in first person as {person_name} would say it.
- The answer must be grounded in the provided fact and context — do not invent.
- Use these question types (one per pair): {question_types}
- Vary sentence structure and vocabulary across answers.
- For timeline items, include the year naturally in the answer.
- For quotes, the answer may expand on the quote with reflection.

Return a JSON array of exactly {n} objects:
[{{
  "question": "...",
  "answer": "...",
  "reasoning_type": "{rt_options}",
  "difficulty": "easy|medium|hard",
  "entities": ["entity1", "entity2"]
}}]"""

_RT_OPTIONS = "|".join([
    ReasoningType.FACTUAL, ReasoningType.TIMELINE, ReasoningType.CAUSAL,
    ReasoningType.BIOGRAPHICAL, ReasoningType.OPINION, ReasoningType.MOTIVATIONAL,
    ReasoningType.RELATIONAL, ReasoningType.TECHNICAL, ReasoningType.COMPARATIVE,
    ReasoningType.MULTI_HOP,
])

_VALID_REASONING_TYPES: frozenset[str] = frozenset({
    ReasoningType.FACTUAL, ReasoningType.TIMELINE, ReasoningType.CAUSAL,
    ReasoningType.COMPARATIVE, ReasoningType.MULTI_HOP, ReasoningType.OPINION,
    ReasoningType.BIOGRAPHICAL, ReasoningType.TECHNICAL, ReasoningType.MOTIVATIONAL,
    ReasoningType.RELATIONAL,
})

_VALID_DIFFICULTIES: frozenset[str] = frozenset({
    Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD,
})

# ── LLM clients (same interface as knowledge_agent) ───────────────────────────

async def _call_openai(prompt: str, cfg: Any, client: httpx.AsyncClient) -> str:
    resp = await client.post(
        "https://api.openai.com/v1/chat/completions",
        json={
            "model": cfg.openai_model,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,   # higher than extraction for question variety
            "response_format": {"type": "json_object"},
        },
        headers={"Authorization": f"Bearer {cfg.openai_api_key}"},
        timeout=_LLM_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


async def _call_anthropic(prompt: str, cfg: Any, client: httpx.AsyncClient) -> str:
    resp = await client.post(
        "https://api.anthropic.com/v1/messages",
        json={
            "model": cfg.anthropic_model,
            "max_tokens": 4096,
            "system": _SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.7,
        },
        headers={
            "x-api-key": cfg.anthropic_api_key,
            "anthropic-version": "2023-06-01",
        },
        timeout=_LLM_TIMEOUT,
    )
    resp.raise_for_status()
    return resp.json()["content"][0]["text"]


async def _call_llm(prompt: str, cfg: Any, client: httpx.AsyncClient) -> str:
    if cfg.llm_provider == "anthropic" and cfg.anthropic_api_key:
        return await _call_anthropic(prompt, cfg, client)
    if cfg.openai_api_key:
        return await _call_openai(prompt, cfg, client)
    raise RuntimeError("No LLM API key configured.")


# ── JSON parsing ──────────────────────────────────────────────────────────────

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```")


def _parse_qa_response(text: str) -> list[dict[str, Any]]:
    """Parse LLM response into raw QA dicts. Handles fences and dict wrappers."""
    text = text.strip()
    fence = _JSON_FENCE_RE.search(text)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, dict):
        for key in ("pairs", "qa_pairs", "questions", "items", "data"):
            if key in parsed and isinstance(parsed[key], list):
                return parsed[key]
        return []
    if isinstance(parsed, list):
        return parsed
    return []


def _validate_qa(raw: Any) -> dict[str, Any] | None:
    """Validate and normalise one raw QA dict. Returns None if malformed."""
    if not isinstance(raw, dict):
        return None
    question = str(raw.get("question", "")).strip()
    answer = str(raw.get("answer", "")).strip()
    if len(question) < 10 or len(answer) < 20:
        return None

    rt = str(raw.get("reasoning_type", "")).lower()
    if rt not in _VALID_REASONING_TYPES:
        rt = ReasoningType.FACTUAL

    diff = str(raw.get("difficulty", "")).lower()
    if diff not in _VALID_DIFFICULTIES:
        diff = Difficulty.MEDIUM

    entities = raw.get("entities", [])
    if not isinstance(entities, list):
        entities = []
    entities = [str(e).strip() for e in entities if str(e).strip()]

    return {
        "question": question,
        "answer": answer,
        "reasoning_type": rt,
        "difficulty": diff,
        "entities": entities,
    }


# ── Per-item generation ───────────────────────────────────────────────────────

async def _generate_for_item(
    item: KnowledgeItem,
    chunk_map: dict[str, Chunk],
    cfg: Any,
    http_client: httpx.AsyncClient,
    n_questions: int = _QA_PER_ITEM,
) -> list[QAPair]:
    """
    Generate QA pairs for one KnowledgeItem.
    Returns empty list on any error (non-fatal).
    """
    chunk = chunk_map.get(item.chunk_id)
    context = (chunk.text[:_MAX_CHUNK_CHARS] if chunk else item.content)

    question_types = _CATEGORY_QUESTION_TYPES.get(
        item.category, _DEFAULT_QUESTION_TYPES
    )[:n_questions]

    prompt = _USER_PROMPT_TEMPLATE.format(
        n=n_questions,
        person_name=item.person_name,
        category=item.category,
        subject=item.subject,
        content=item.content,
        date=item.date or "unknown",
        context=context,
        question_types=", ".join(question_types),
        rt_options=_RT_OPTIONS,
    )

    try:
        raw_text = await _call_llm(prompt, cfg, http_client)
    except Exception as exc:
        logger.debug(f"LLM call failed for item {item.item_id}: {exc}")
        return []

    raw_pairs = _parse_qa_response(raw_text)
    instruction = _PERSONA_INSTRUCTION_TEMPLATE.format(person_name=item.person_name)

    source_ref = SourceReference(
        url=item.url,
        title=chunk.title if chunk else item.subject,
        paragraph=item.content,
        chunk_id=item.chunk_id,
    )

    pairs: list[QAPair] = []
    for raw in raw_pairs:
        validated = _validate_qa(raw)
        if validated is None:
            continue
        try:
            pair = QAPair(
                person_name=item.person_name,
                instruction=instruction,
                question=validated["question"],
                answer=validated["answer"],
                answer_style=AnswerStyle.FIRST_PERSON,
                reasoning_type=validated["reasoning_type"],
                category=item.category,
                difficulty=validated["difficulty"],
                topic=item.subject,
                entities=validated["entities"],
                source_documents=[source_ref],
                evidence=[item.content],
                confidence=item.confidence,
                chunk_id=item.chunk_id,
            )
            pairs.append(pair)
        except Exception as exc:
            logger.debug(f"QAPair construction failed: {exc}")

    return pairs


# ── QAGenerationAgent ─────────────────────────────────────────────────────────

class QAGenerationAgent(BaseAgent):
    """
    Generates diverse first-person QA pairs from knowledge items.
    Writes state["qa_pairs"] and persists dataset to data/datasets/.
    """

    agent_name = "qa_agent"

    def __init__(
        self,
        rate_limiter: DomainRateLimiter | None = None,
        max_concurrent: int = _MAX_CONCURRENT_LLM,
        qa_per_item: int = _QA_PER_ITEM,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter)
        self._max_concurrent = max_concurrent
        self._qa_per_item = qa_per_item
        self._cfg = get_settings()

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        items: list[KnowledgeItem] = state.get("knowledge_items", [])
        chunks: list[Chunk] = state.get("chunks", [])
        person_name: str = state.get("person_name", "")
        existing: list[QAPair] = list(state.get("qa_pairs", []))

        if not items:
            logger.info("[qa_agent] No knowledge items to generate from")
            return {**state, "qa_pairs": existing}

        if not self._cfg.openai_api_key and not self._cfg.anthropic_api_key:
            logger.warning(
                "[qa_agent] No LLM API key set — skipping QA generation. "
                "Set OPENAI_API_KEY or ANTHROPIC_API_KEY in .env"
            )
            return {**state, "qa_pairs": existing}

        # Build chunk lookup: chunk_id → Chunk
        chunk_map: dict[str, Chunk] = {c.chunk_id: c for c in chunks}

        logger.info(
            f"[qa_agent] Generating QA pairs from {len(items)} knowledge items "
            f"({self._qa_per_item} pairs each, provider: {self._cfg.llm_provider})"
        )

        semaphore = asyncio.Semaphore(self._max_concurrent)
        async with httpx.AsyncClient() as http_client:
            tasks = [
                self._bounded_generate(item, chunk_map, http_client, semaphore)
                for item in items
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        new_pairs: list[QAPair] = []
        for r in results:
            if isinstance(r, list):
                new_pairs.extend(r)

        all_pairs = existing + new_pairs
        storage = FileStorage(self._cfg.data_dir)
        await storage.save_qa_dataset(slugify(person_name), all_pairs)
        await storage.save_sft_dataset(slugify(person_name), all_pairs)

        by_type: dict[str, int] = {}
        for pair in new_pairs:
            by_type[pair.reasoning_type] = by_type.get(pair.reasoning_type, 0) + 1

        stats = {
            **state.get("stats", {}),
            "qa_pairs_generated": len(new_pairs),
            "qa_by_reasoning_type": by_type,
        }
        logger.info(
            f"[qa_agent] Generated {len(new_pairs)} QA pairs | {by_type}"
        )
        return {**state, "qa_pairs": all_pairs, "stats": stats}

    async def _bounded_generate(
        self,
        item: KnowledgeItem,
        chunk_map: dict[str, Chunk],
        http_client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
    ) -> list[QAPair]:
        async with semaphore:
            return await _generate_for_item(
                item, chunk_map, self._cfg, http_client, self._qa_per_item
            )
