"""
Unit tests for QAGenerationAgent.

All LLM calls are mocked. Tests cover: JSON parsing, QA validation,
persona instruction, chunk lookup, error isolation, and execute() behaviour.
"""

from __future__ import annotations

import json
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.qa_agent import (
    QAGenerationAgent,
    _parse_qa_response,
    _validate_qa,
    _generate_for_item,
    _VALID_REASONING_TYPES,
    _VALID_DIFFICULTIES,
)
from models.chunk import Chunk
from models.knowledge import KnowledgeCategory, KnowledgeItem
from models.qa_pair import AnswerStyle, QAPair, ReasoningType

PERSON = "Mahatma Gandhi"


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _item(
    category: str = KnowledgeCategory.FACT,
    content: str = "Gandhi was born on 2 October 1869 in Porbandar, Gujarat.",
    chunk_id: str = "chunk_001",
) -> KnowledgeItem:
    return KnowledgeItem(
        chunk_id=chunk_id,
        source_id="src_001",
        url="https://example.com/gandhi",
        person_name=PERSON,
        category=category,
        subject="birth in Porbandar",
        content=content,
        date="1869-10-02",
        confidence=0.9,
    )


def _chunk(chunk_id: str = "chunk_001") -> Chunk:
    return Chunk(
        doc_id="doc_001",
        source_id="src_001",
        url="https://example.com/gandhi",
        title="Gandhi Biography",
        person_name=PERSON,
        text=(
            "Mahatma Gandhi was born on 2 October 1869 in the coastal town of Porbandar, "
            "in present-day Gujarat, India. He studied law in London and later returned "
            "to India to lead the independence movement through nonviolent resistance."
        ),
        chunk_index=0,
        total_chunks=1,
    )


def _state(
    items: list[KnowledgeItem],
    chunks: list[Chunk] | None = None,
    existing: list[QAPair] | None = None,
) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-qa-001",
        "sources": [],
        "documents": [],
        "chunks": chunks or [],
        "knowledge_items": items,
        "qa_pairs": existing or [],
        "errors": [],
        "stats": {},
    }


SAMPLE_QA_JSON = json.dumps([
    {
        "question": "Where were you born?",
        "answer": "I was born on 2 October 1869 in Porbandar, a coastal town in Gujarat.",
        "reasoning_type": "factual",
        "difficulty": "easy",
        "entities": ["Porbandar", "Gujarat", "1869"],
    },
    {
        "question": "What was your early childhood like in Porbandar?",
        "answer": "Growing up in Porbandar, I was deeply influenced by my mother's devotion and the sea.",
        "reasoning_type": "biographical",
        "difficulty": "medium",
        "entities": ["Porbandar"],
    },
    {
        "question": "How did your birthplace shape your values?",
        "answer": "Porbandar taught me the value of simplicity and community from a very young age.",
        "reasoning_type": "causal",
        "difficulty": "medium",
        "entities": ["Porbandar"],
    },
])


# ── JSON parsing ──────────────────────────────────────────────────────────────

class TestParseQaResponse:
    def test_bare_array(self):
        result = _parse_qa_response(SAMPLE_QA_JSON)
        assert len(result) == 3

    def test_wrapped_pairs_key(self):
        wrapped = json.dumps({"pairs": json.loads(SAMPLE_QA_JSON)})
        assert len(_parse_qa_response(wrapped)) == 3

    def test_wrapped_qa_pairs_key(self):
        wrapped = json.dumps({"qa_pairs": json.loads(SAMPLE_QA_JSON)})
        assert len(_parse_qa_response(wrapped)) == 3

    def test_strips_markdown_fences(self):
        fenced = f"```json\n{SAMPLE_QA_JSON}\n```"
        assert len(_parse_qa_response(fenced)) == 3

    def test_empty_array(self):
        assert _parse_qa_response("[]") == []

    def test_invalid_json(self):
        assert _parse_qa_response("not json") == []

    def test_empty_string(self):
        assert _parse_qa_response("") == []


# ── QA validation ─────────────────────────────────────────────────────────────

class TestValidateQa:
    def test_valid_pair_passes(self):
        raw = {
            "question": "Where were you born?",
            "answer": "I was born in Porbandar, a coastal town in Gujarat, India, on the second of October.",
            "reasoning_type": "factual",
            "difficulty": "easy",
            "entities": ["Porbandar"],
        }
        result = _validate_qa(raw)
        assert result is not None
        assert result["reasoning_type"] == "factual"
        assert result["difficulty"] == "easy"

    def test_short_question_fails(self):
        raw = {
            "question": "Born?",
            "answer": "Yes I was born in Porbandar.",
            "reasoning_type": "factual",
            "difficulty": "easy",
            "entities": [],
        }
        assert _validate_qa(raw) is None

    def test_short_answer_fails(self):
        raw = {
            "question": "Where were you born?",
            "answer": "Porbandar.",
            "reasoning_type": "factual",
            "difficulty": "easy",
            "entities": [],
        }
        assert _validate_qa(raw) is None

    def test_invalid_reasoning_type_defaults_to_factual(self):
        raw = {
            "question": "Where were you born exactly?",
            "answer": "I was born in Porbandar, a beautiful coastal town in Gujarat, India.",
            "reasoning_type": "nonsense_type",
            "difficulty": "easy",
            "entities": [],
        }
        result = _validate_qa(raw)
        assert result is not None
        assert result["reasoning_type"] == ReasoningType.FACTUAL

    def test_invalid_difficulty_defaults_to_medium(self):
        raw = {
            "question": "Where were you born exactly?",
            "answer": "I was born in Porbandar, a beautiful coastal town in Gujarat, India.",
            "reasoning_type": "factual",
            "difficulty": "super_hard",
            "entities": [],
        }
        result = _validate_qa(raw)
        assert result is not None
        assert result["difficulty"] == "medium"

    def test_non_dict_returns_none(self):
        assert _validate_qa("string") is None
        assert _validate_qa(None) is None
        assert _validate_qa(42) is None

    def test_entities_coerced_to_strings(self):
        raw = {
            "question": "Where were you born exactly?",
            "answer": "I was born in Porbandar, a beautiful coastal town in Gujarat, India.",
            "reasoning_type": "factual",
            "difficulty": "easy",
            "entities": [123, "Porbandar"],
        }
        result = _validate_qa(raw)
        assert all(isinstance(e, str) for e in result["entities"])


# ── _generate_for_item ────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestGenerateForItem:

    @patch("agents.qa_agent._call_llm", new_callable=AsyncMock)
    async def test_produces_qa_pairs(self, mock_llm):
        mock_llm.return_value = SAMPLE_QA_JSON
        item = _item()
        chunk_map = {"chunk_001": _chunk()}
        mock_cfg = MagicMock(
            openai_api_key="sk-test", anthropic_api_key="", llm_provider="openai",
            openai_model="gpt-4o", anthropic_model="claude-3",
        )
        pairs = await _generate_for_item(item, chunk_map, mock_cfg, MagicMock(), n_questions=3)

        assert len(pairs) == 3
        assert all(isinstance(p, QAPair) for p in pairs)

    @patch("agents.qa_agent._call_llm", new_callable=AsyncMock)
    async def test_answer_style_is_first_person(self, mock_llm):
        mock_llm.return_value = SAMPLE_QA_JSON
        item = _item()
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        pairs = await _generate_for_item(item, {}, mock_cfg, MagicMock())
        assert all(p.answer_style == AnswerStyle.FIRST_PERSON for p in pairs)

    @patch("agents.qa_agent._call_llm", new_callable=AsyncMock)
    async def test_source_reference_set(self, mock_llm):
        mock_llm.return_value = SAMPLE_QA_JSON
        item = _item()
        chunk_map = {"chunk_001": _chunk()}
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        pairs = await _generate_for_item(item, chunk_map, mock_cfg, MagicMock())
        assert all(len(p.source_documents) == 1 for p in pairs)
        assert all(p.source_documents[0].url == item.url for p in pairs)

    @patch("agents.qa_agent._call_llm", new_callable=AsyncMock)
    async def test_evidence_field_set(self, mock_llm):
        mock_llm.return_value = SAMPLE_QA_JSON
        item = _item()
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        pairs = await _generate_for_item(item, {}, mock_cfg, MagicMock())
        assert all(len(p.evidence) == 1 for p in pairs)
        assert all(p.evidence[0] == item.content for p in pairs)

    @patch("agents.qa_agent._call_llm", new_callable=AsyncMock)
    async def test_llm_failure_returns_empty(self, mock_llm):
        mock_llm.side_effect = RuntimeError("API down")
        item = _item()
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        pairs = await _generate_for_item(item, {}, mock_cfg, MagicMock())
        assert pairs == []

    @patch("agents.qa_agent._call_llm", new_callable=AsyncMock)
    async def test_chunk_id_propagated(self, mock_llm):
        mock_llm.return_value = SAMPLE_QA_JSON
        item = _item(chunk_id="chunk_xyz")
        mock_cfg = MagicMock(openai_api_key="key", anthropic_api_key="", llm_provider="openai",
                             openai_model="gpt-4o", anthropic_model="claude-3")
        pairs = await _generate_for_item(item, {}, mock_cfg, MagicMock())
        assert all(p.chunk_id == "chunk_xyz" for p in pairs)


# ── QAGenerationAgent.execute ─────────────────────────────────────────────────

@pytest.mark.asyncio
class TestQAGenerationAgentExecute:

    @patch("agents.qa_agent._generate_for_item", new_callable=AsyncMock)
    @patch("agents.qa_agent.FileStorage")
    async def test_produces_qa_pairs(self, mock_storage_cls, mock_gen):
        mock_storage_cls.return_value = AsyncMock()
        mock_gen.return_value = [
            QAPair(
                person_name=PERSON,
                instruction="You are Gandhi.",
                question="Where were you born?",
                answer="I was born in Porbandar, Gujarat.",
                evidence=["Gandhi was born in Porbandar."],
            )
        ]
        agent = QAGenerationAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="",
                               llm_provider="openai", openai_model="gpt-4o",
                               data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state([_item()], chunks=[_chunk()]))

        assert len(result["qa_pairs"]) == 1

    @patch("agents.qa_agent.FileStorage")
    async def test_skips_when_no_api_key(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        agent = QAGenerationAgent()
        agent._cfg = MagicMock(openai_api_key="", anthropic_api_key="", llm_provider="openai")
        result = await agent.execute(_state([_item()]))

        assert result["qa_pairs"] == []

    @patch("agents.qa_agent._generate_for_item", new_callable=AsyncMock)
    @patch("agents.qa_agent.FileStorage")
    async def test_no_items_returns_empty(self, mock_storage_cls, mock_gen):
        mock_storage_cls.return_value = AsyncMock()
        agent = QAGenerationAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="",
                               llm_provider="openai", openai_model="gpt-4o",
                               data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state([]))

        assert result["qa_pairs"] == []
        mock_gen.assert_not_called()

    @patch("agents.qa_agent._generate_for_item", new_callable=AsyncMock)
    @patch("agents.qa_agent.FileStorage")
    async def test_stats_populated(self, mock_storage_cls, mock_gen):
        mock_storage_cls.return_value = AsyncMock()
        mock_gen.return_value = [
            QAPair(person_name=PERSON, instruction="You are Gandhi.",
                   question="Where were you born?",
                   answer="I was born in Porbandar, Gujarat, India.",
                   evidence=["Gandhi was born in Porbandar."])
        ]
        agent = QAGenerationAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="",
                               llm_provider="openai", openai_model="gpt-4o",
                               data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state([_item()]))

        assert "qa_pairs_generated" in result["stats"]
        assert result["stats"]["qa_pairs_generated"] == 1

    @patch("agents.qa_agent._generate_for_item", new_callable=AsyncMock)
    @patch("agents.qa_agent.FileStorage")
    async def test_existing_pairs_preserved(self, mock_storage_cls, mock_gen):
        mock_storage_cls.return_value = AsyncMock()
        mock_gen.return_value = []

        existing = [
            QAPair(person_name=PERSON, instruction="You are Gandhi.",
                   question="What is ahimsa?",
                   answer="Ahimsa is the philosophy of nonviolence that guided my entire life.",
                   evidence=["Gandhi believed in ahimsa."])
        ]
        agent = QAGenerationAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="",
                               llm_provider="openai", openai_model="gpt-4o",
                               data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state([_item()], existing=existing))

        assert len(result["qa_pairs"]) == 1
        assert result["qa_pairs"][0].question == "What is ahimsa?"

    @patch("agents.qa_agent._generate_for_item", new_callable=AsyncMock)
    @patch("agents.qa_agent.FileStorage")
    async def test_multiple_items_all_processed(self, mock_storage_cls, mock_gen):
        mock_storage_cls.return_value = AsyncMock()

        def _make_pair(item, *_):
            return [QAPair(person_name=PERSON, instruction="You are Gandhi.",
                           question=f"Question for {item.subject}?",
                           answer=f"I can speak about {item.subject} at length.",
                           evidence=[item.content])]

        mock_gen.side_effect = _make_pair

        items = [_item(chunk_id=f"chunk_{i}", content=f"Fact {i} about Gandhi history.") for i in range(4)]
        agent = QAGenerationAgent()
        agent._cfg = MagicMock(openai_api_key="key", anthropic_api_key="",
                               llm_provider="openai", openai_model="gpt-4o",
                               data_dir=agent._cfg.data_dir)
        result = await agent.execute(_state(items))

        assert len(result["qa_pairs"]) == 4
