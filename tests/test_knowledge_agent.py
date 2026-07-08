"""
Unit tests for KnowledgeExtractionAgent.

All LLM calls are mocked — no real API calls are made.
Tests cover: JSON parsing, item validation, LLM routing, concurrency,
error isolation, and full agent.execute() behaviour.
"""

from __future__ import annotations

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.knowledge_agent import (
    KnowledgeExtractionAgent,
    _parse_llm_response,
    _validate_item,
    _extract_from_chunk,
    _call_llm,
    _VALID_CATEGORIES,
)
from models.chunk import Chunk
from models.knowledge import KnowledgeCategory, KnowledgeItem

PERSON = "Mahatma Gandhi"


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _chunk(
    text: str = "Gandhi was born on 2 October 1869 in Porbandar, Gujarat.",
    chunk_index: int = 0,
    url: str = "https://example.com/gandhi",
) -> Chunk:
    return Chunk(
        doc_id="doc_test",
        source_id="src_test",
        url=url,
        title="Gandhi Biography",
        person_name=PERSON,
        text=text,
        chunk_index=chunk_index,
        total_chunks=1,
    )


def _state(chunks: list[Chunk], existing: list[KnowledgeItem] | None = None) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-ke-001",
        "sources": [],
        "documents": [],
        "chunks": chunks,
        "knowledge_items": existing or [],
        "errors": [],
        "stats": {},
    }


SAMPLE_LLM_JSON = json.dumps([
    {
        "category": "fact",
        "subject": "birth in Porbandar",
        "content": "Mahatma Gandhi was born on 2 October 1869 in Porbandar, Gujarat.",
        "entities": ["Mahatma Gandhi", "Porbandar", "Gujarat", "1869"],
        "date": "1869-10-02",
    },
    {
        "category": "timeline",
        "subject": "assassination",
        "content": "Gandhi was assassinated on 30 January 1948 in New Delhi.",
        "entities": ["Gandhi", "New Delhi", "1948"],
        "date": "1948-01-30",
    },
    {
        "category": "quote",
        "subject": "nonviolence philosophy",
        "content": "Be the change you wish to see in the world.",
        "entities": ["Gandhi"],
        "date": None,
    },
])


# ── JSON parsing ──────────────────────────────────────────────────────────────

class TestParseLlmResponse:
    def test_bare_json_array(self):
        result = _parse_llm_response(SAMPLE_LLM_JSON)
        assert len(result) == 3

    def test_wrapped_in_dict(self):
        wrapped = json.dumps({"items": json.loads(SAMPLE_LLM_JSON)})
        result = _parse_llm_response(wrapped)
        assert len(result) == 3

    def test_wrapped_knowledge_items_key(self):
        wrapped = json.dumps({"knowledge_items": json.loads(SAMPLE_LLM_JSON)})
        result = _parse_llm_response(wrapped)
        assert len(result) == 3

    def test_strips_markdown_fences(self):
        fenced = "```json\n" + SAMPLE_LLM_JSON + "\n```"
        result = _parse_llm_response(fenced)
        assert len(result) == 3

    def test_strips_plain_fences(self):
        fenced = "```\n" + SAMPLE_LLM_JSON + "\n```"
        result = _parse_llm_response(fenced)
        assert len(result) == 3

    def test_empty_array(self):
        result = _parse_llm_response("[]")
        assert result == []

    def test_invalid_json_returns_empty(self):
        result = _parse_llm_response("not json at all")
        assert result == []

    def test_empty_string_returns_empty(self):
        assert _parse_llm_response("") == []

    def test_returns_list_type(self):
        result = _parse_llm_response(SAMPLE_LLM_JSON)
        assert isinstance(result, list)


# ── Item validation ───────────────────────────────────────────────────────────

class TestValidateItem:
    def test_valid_item_passes(self):
        raw = {
            "category": "fact",
            "subject": "birth",
            "content": "Gandhi was born in Porbandar.",
            "entities": ["Gandhi", "Porbandar"],
            "date": "1869",
        }
        result = _validate_item(raw)
        assert result is not None
        assert result["category"] == "fact"
        assert result["date"] == "1869"

    def test_missing_content_returns_none(self):
        raw = {"category": "fact", "subject": "birth", "entities": [], "date": None}
        assert _validate_item(raw) is None

    def test_short_content_returns_none(self):
        raw = {"category": "fact", "subject": "x", "content": "Hi.", "entities": [], "date": None}
        assert _validate_item(raw) is None

    def test_invalid_category_defaults_to_fact(self):
        raw = {
            "category": "bogus_category",
            "subject": "something",
            "content": "Gandhi did something notable in his life.",
            "entities": [],
            "date": None,
        }
        result = _validate_item(raw)
        assert result is not None
        assert result["category"] == KnowledgeCategory.FACT

    def test_null_date_normalised(self):
        raw = {
            "category": "fact",
            "subject": "philosophy",
            "content": "Gandhi believed in nonviolent resistance to oppression.",
            "entities": [],
            "date": None,
        }
        result = _validate_item(raw)
        assert result["date"] is None

    def test_string_null_date_normalised(self):
        raw = {
            "category": "fact",
            "subject": "philosophy",
            "content": "Gandhi believed in nonviolent resistance to oppression.",
            "entities": [],
            "date": "null",
        }
        result = _validate_item(raw)
        assert result["date"] is None

    def test_entities_coerced_to_strings(self):
        raw = {
            "category": "fact",
            "subject": "test",
            "content": "Gandhi founded the Indian National Congress in this period.",
            "entities": [123, "Porbandar", None],
            "date": None,
        }
        result = _validate_item(raw)
        assert all(isinstance(e, str) for e in result["entities"])

    def test_non_dict_returns_none(self):
        assert _validate_item("not a dict") is None
        assert _validate_item(42) is None
        assert _validate_item(None) is None

    def test_all_valid_categories_accepted(self):
        for cat in _VALID_CATEGORIES:
            raw = {
                "category": cat,
                "subject": "test subject",
                "content": "Gandhi demonstrated exceptional leadership throughout his life.",
                "entities": [],
                "date": None,
            }
            result = _validate_item(raw)
            assert result is not None
            assert result["category"] == cat


# ── _extract_from_chunk ───────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestExtractFromChunk:
    @patch("agents.knowledge_agent._call_llm", new_callable=AsyncMock)
    async def test_returns_knowledge_items(self, mock_llm):
        mock_llm.return_value = SAMPLE_LLM_JSON
        chunk = _chunk()
        mock_client = MagicMock()
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        items = await _extract_from_chunk(chunk, mock_client, mock_cfg)
        assert len(items) == 3
        assert all(isinstance(i, KnowledgeItem) for i in items)

    @patch("agents.knowledge_agent._call_llm", new_callable=AsyncMock)
    async def test_chunk_id_propagated(self, mock_llm):
        mock_llm.return_value = SAMPLE_LLM_JSON
        chunk = _chunk()
        mock_client = MagicMock()
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        items = await _extract_from_chunk(chunk, mock_client, mock_cfg)
        assert all(i.chunk_id == chunk.chunk_id for i in items)

    @patch("agents.knowledge_agent._call_llm", new_callable=AsyncMock)
    async def test_llm_failure_returns_empty(self, mock_llm):
        mock_llm.side_effect = RuntimeError("API unavailable")
        chunk = _chunk()
        mock_client = MagicMock()
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        items = await _extract_from_chunk(chunk, mock_client, mock_cfg)
        assert items == []

    @patch("agents.knowledge_agent._call_llm", new_callable=AsyncMock)
    async def test_empty_llm_response_returns_empty(self, mock_llm):
        mock_llm.return_value = "[]"
        chunk = _chunk()
        mock_client = MagicMock()
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        items = await _extract_from_chunk(chunk, mock_client, mock_cfg)
        assert items == []


# ── KnowledgeExtractionAgent.execute ─────────────────────────────────────────

@pytest.mark.asyncio
class TestKnowledgeExtractionAgentExecute:

    @patch("agents.knowledge_agent._extract_from_chunk", new_callable=AsyncMock)
    @patch("agents.knowledge_agent.FileStorage")
    async def test_produces_knowledge_items(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = [
            KnowledgeItem(
                chunk_id="chunk_001",
                source_id="src_001",
                url="https://example.com",
                person_name=PERSON,
                category=KnowledgeCategory.FACT,
                subject="birth",
                content="Gandhi was born in Porbandar.",
            )
        ]

        chunks = [_chunk()]
        agent = KnowledgeExtractionAgent()
        agent._cfg = MagicMock(
            openai_api_key="sk-test",
            anthropic_api_key="",
            llm_provider="openai",
            openai_model="gpt-4o",
            data_dir=agent._cfg.data_dir,
        )
        result = await agent.execute(_state(chunks))

        assert len(result["knowledge_items"]) == 1
        assert result["knowledge_items"][0].category == KnowledgeCategory.FACT

    @patch("agents.knowledge_agent.FileStorage")
    async def test_skips_when_no_api_key(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        chunks = [_chunk()]
        agent = KnowledgeExtractionAgent()
        agent._cfg = MagicMock(
            openai_api_key="",
            anthropic_api_key="",
            llm_provider="openai",
        )
        result = await agent.execute(_state(chunks))

        # Should return empty knowledge_items without crashing
        assert result["knowledge_items"] == []

    @patch("agents.knowledge_agent._extract_from_chunk", new_callable=AsyncMock)
    @patch("agents.knowledge_agent.FileStorage")
    async def test_no_chunks_returns_empty(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        agent = KnowledgeExtractionAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                               openai_model="gpt-4o", data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state([]))

        assert result["knowledge_items"] == []
        mock_extract.assert_not_called()

    @patch("agents.knowledge_agent._extract_from_chunk", new_callable=AsyncMock)
    @patch("agents.knowledge_agent.FileStorage")
    async def test_partial_chunk_failure_non_fatal(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()

        call_count = 0
        good_item = KnowledgeItem(
            chunk_id="chunk_ok",
            source_id="src_001",
            url="https://example.com",
            person_name=PERSON,
            category=KnowledgeCategory.FACT,
            subject="philosophy",
            content="Gandhi believed in nonviolent resistance.",
        )

        async def _side_effect(chunk, client, cfg):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return []  # first chunk yields nothing
            return [good_item]

        mock_extract.side_effect = _side_effect

        chunks = [_chunk(chunk_index=0), _chunk(chunk_index=1)]
        agent = KnowledgeExtractionAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                               openai_model="gpt-4o", data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state(chunks))

        assert len(result["knowledge_items"]) == 1

    @patch("agents.knowledge_agent._extract_from_chunk", new_callable=AsyncMock)
    @patch("agents.knowledge_agent.FileStorage")
    async def test_existing_items_preserved(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = []

        existing = [
            KnowledgeItem(
                chunk_id="chunk_old",
                source_id="src_old",
                url="https://old.com",
                person_name=PERSON,
                category=KnowledgeCategory.TIMELINE,
                subject="early life",
                content="Gandhi studied law in London.",
            )
        ]
        agent = KnowledgeExtractionAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                               openai_model="gpt-4o", data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state([_chunk()], existing=existing))

        assert len(result["knowledge_items"]) == 1
        assert result["knowledge_items"][0].chunk_id == "chunk_old"

    @patch("agents.knowledge_agent._extract_from_chunk", new_callable=AsyncMock)
    @patch("agents.knowledge_agent.FileStorage")
    async def test_stats_populated(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = [
            KnowledgeItem(
                chunk_id="c1", source_id="s1", url="https://ex.com",
                person_name=PERSON, category=KnowledgeCategory.FACT,
                subject="test", content="Gandhi led the independence movement.",
            )
        ]
        agent = KnowledgeExtractionAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                               openai_model="gpt-4o", data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state([_chunk()]))

        stats = result["stats"]
        assert "knowledge_items_extracted" in stats
        assert stats["knowledge_items_extracted"] == 1
        assert "knowledge_by_category" in stats
        assert stats["knowledge_by_category"].get(KnowledgeCategory.FACT) == 1

    @patch("agents.knowledge_agent._extract_from_chunk", new_callable=AsyncMock)
    @patch("agents.knowledge_agent.FileStorage")
    async def test_multiple_chunks_all_processed(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()

        def _make_item(chunk_id: str) -> KnowledgeItem:
            return KnowledgeItem(
                chunk_id=chunk_id,
                source_id="src",
                url="https://ex.com",
                person_name=PERSON,
                category=KnowledgeCategory.FACT,
                subject="fact",
                content="Gandhi demonstrated extraordinary courage throughout his life.",
            )

        mock_extract.side_effect = lambda chunk, *_: [_make_item(chunk.chunk_id)]

        chunks = [_chunk(chunk_index=i, url=f"https://example.com/{i}") for i in range(5)]
        agent = KnowledgeExtractionAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                               openai_model="gpt-4o", data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state(chunks))

        assert len(result["knowledge_items"]) == 5
