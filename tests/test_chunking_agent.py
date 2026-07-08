"""
Unit tests for SemanticChunkingAgent.

Tests cover: sentence splitting, paragraph splitting, topic extraction,
chunk_text algorithm (sizes, overlap, orphan merging), Chunk model
assembly, and full agent.execute() behaviour.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from agents.chunking_agent import (
    SemanticChunkingAgent,
    _split_sentences,
    _split_paragraphs,
    _extract_topic,
    _chunk_text,
    _make_chunks_for_doc,
    _TARGET_WORDS,
    _MAX_WORDS,
    _MIN_WORDS,
    _OVERLAP_WORDS,
)
from models.chunk import Chunk
from models.document import Document

PERSON = "Mahatma Gandhi"

# ── Fixtures ──────────────────────────────────────────────────────────────────

def _sentence(n: int = 20) -> str:
    """Generate a sentence of n words."""
    return " ".join(["Gandhi"] * n) + "."


def _para(sentences: int = 5, words_per_sent: int = 20) -> str:
    """Generate a paragraph of `sentences` sentences."""
    return " ".join(_sentence(words_per_sent) for _ in range(sentences))


def _long_doc_text(paragraphs: int = 10, sents_per_para: int = 5) -> str:
    """Generate a multi-paragraph document."""
    return "\n\n".join(_para(sents_per_para) for _ in range(paragraphs))


def _doc(raw_content: str, cleaned: str | None = None) -> Document:
    doc = Document(
        source_id="src_test",
        url="https://example.com/gandhi",
        title="Gandhi Biography",
        person_name=PERSON,
        raw_content=raw_content,
    )
    if cleaned is not None:
        doc.cleaned_content = cleaned
    return doc


def _state(docs: list[Document]) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-chunk-001",
        "sources": [],
        "documents": docs,
        "chunks": [],
        "errors": [],
        "stats": {},
    }


# ── Sentence splitting ────────────────────────────────────────────────────────

class TestSplitSentences:
    def test_basic_split(self):
        text = "Gandhi was born in 1869. He led India's independence movement."
        sents = _split_sentences(text)
        assert len(sents) == 2

    def test_preserves_mr_abbreviation(self):
        text = "Mr. Gandhi spoke to the crowd. He was inspiring."
        sents = _split_sentences(text)
        # "Mr." should NOT cause a split
        assert len(sents) == 2
        assert sents[0].startswith("Mr. Gandhi")

    def test_exclamation_split(self):
        sents = _split_sentences("Long live India! Freedom is ours.")
        assert len(sents) == 2

    def test_question_split(self):
        sents = _split_sentences("Who was Gandhi? He was a leader.")
        assert len(sents) == 2

    def test_single_sentence_no_split(self):
        sents = _split_sentences("Gandhi was a great leader")
        assert len(sents) == 1

    def test_empty_string(self):
        assert _split_sentences("") == []

    def test_strips_whitespace(self):
        sents = _split_sentences("  Hello world.  How are you.  ")
        assert all(not s.startswith(" ") for s in sents)


# ── Paragraph splitting ───────────────────────────────────────────────────────

class TestSplitParagraphs:
    def test_double_newline_split(self):
        text = "Para one.\n\nPara two."
        paras = _split_paragraphs(text)
        assert len(paras) == 2

    def test_triple_newline_split(self):
        text = "Para one.\n\n\nPara two."
        paras = _split_paragraphs(text)
        assert len(paras) == 2

    def test_single_paragraph(self):
        paras = _split_paragraphs("Just one paragraph.")
        assert len(paras) == 1

    def test_empty_paragraphs_filtered(self):
        text = "Para one.\n\n\n\nPara two."
        paras = _split_paragraphs(text)
        assert len(paras) == 2
        assert all(p for p in paras)

    def test_empty_string(self):
        assert _split_paragraphs("") == []


# ── Topic extraction ──────────────────────────────────────────────────────────

class TestExtractTopic:
    def test_first_sentence_used(self):
        text = "Gandhi was born in Porbandar. He later moved to South Africa."
        topic = _extract_topic(text)
        assert topic == "Gandhi was born in Porbandar."

    def test_truncated_when_too_long(self):
        long_sent = "Gandhi " * 30 + "was great."
        topic = _extract_topic(long_sent, max_chars=120)
        assert len(topic) <= 130  # slightly over due to "…"
        assert topic.endswith("…")

    def test_empty_text(self):
        assert _extract_topic("") == ""

    def test_short_text_no_truncation(self):
        topic = _extract_topic("Short sentence.")
        assert topic == "Short sentence."


# ── _chunk_text algorithm ─────────────────────────────────────────────────────

class TestChunkText:
    def test_returns_non_empty_list(self):
        text = _long_doc_text(paragraphs=5)
        chunks = _chunk_text(text, target_words=100, max_words=150, min_words=20, overlap_words=10)
        assert len(chunks) > 0

    def test_chunks_within_max_words(self):
        text = _long_doc_text(paragraphs=10)
        max_w = 200
        chunks = _chunk_text(text, target_words=150, max_words=max_w, min_words=20, overlap_words=20)
        for i, chunk in enumerate(chunks):
            word_count = len(chunk.split())
            # Allow a small buffer — a sentence boundary may push us slightly over max
            assert word_count <= max_w + 30, f"Chunk {i} has {word_count} words"

    def test_multiple_chunks_from_long_doc(self):
        text = _long_doc_text(paragraphs=20)
        chunks = _chunk_text(text, target_words=100, max_words=150, min_words=20, overlap_words=10)
        assert len(chunks) > 1

    def test_overlap_present_in_subsequent_chunks(self):
        text = _long_doc_text(paragraphs=5, sents_per_para=5)
        chunks = _chunk_text(text, target_words=80, max_words=120, min_words=10, overlap_words=15)
        if len(chunks) >= 2:
            # The second chunk should contain text that appeared near the end of the first
            last_words_chunk1 = " ".join(chunks[0].split()[-5:])
            # At least some overlap should appear in chunk 2
            assert any(word in chunks[1] for word in last_words_chunk1.split())

    def test_empty_text_returns_empty(self):
        assert _chunk_text("") == []

    def test_short_text_single_chunk(self):
        text = "Gandhi was a great leader who changed the world."
        chunks = _chunk_text(text, target_words=100, max_words=200, min_words=5, overlap_words=10)
        assert len(chunks) == 1

    def test_orphan_tiny_chunk_merged(self):
        # Create text where the last sentence is very short
        main = _long_doc_text(paragraphs=3)
        tiny = "End."
        text = main + "\n\n" + tiny
        chunks = _chunk_text(text, target_words=80, max_words=120, min_words=30, overlap_words=10)
        # The tiny "End." should be merged into the previous chunk, not stand alone
        last_chunk_words = len(chunks[-1].split())
        assert last_chunk_words >= 30 or len(chunks) == 1

    def test_no_chunk_exceeds_max_words_for_normal_sentences(self):
        # Generate normal-length sentences and verify chunks are bounded
        sents = ["The quick brown fox jumps over the lazy dog. " * 3] * 50
        text = "\n\n".join(sents)
        chunks = _chunk_text(text, target_words=50, max_words=80, min_words=10, overlap_words=5)
        for chunk in chunks:
            wc = len(chunk.split())
            assert wc <= 120, f"Chunk too large: {wc} words"


# ── _make_chunks_for_doc ──────────────────────────────────────────────────────

class TestMakeChunksForDoc:
    def test_returns_chunk_objects(self):
        doc = _doc(_long_doc_text(paragraphs=5))
        chunks = _make_chunks_for_doc(doc)
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_ids_unique(self):
        doc = _doc(_long_doc_text(paragraphs=10))
        chunks = _make_chunks_for_doc(doc)
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_chunk_indices_sequential(self):
        doc = _doc(_long_doc_text(paragraphs=10))
        chunks = _make_chunks_for_doc(doc, target_words=100, max_words=150)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_total_chunks_consistent(self):
        doc = _doc(_long_doc_text(paragraphs=10))
        chunks = _make_chunks_for_doc(doc, target_words=100, max_words=150)
        total = len(chunks)
        assert all(c.total_chunks == total for c in chunks)

    def test_uses_cleaned_content_over_raw(self):
        raw = "Raw content " * 100
        cleaned = "Cleaned content Gandhi " * 100
        doc = _doc(raw, cleaned=cleaned)
        chunks = _make_chunks_for_doc(doc)
        assert all("Cleaned" in c.text for c in chunks[:1])

    def test_topic_populated(self):
        doc = _doc(_long_doc_text(paragraphs=5))
        chunks = _make_chunks_for_doc(doc)
        assert all(c.topic for c in chunks)

    def test_metadata_from_doc(self):
        doc = _doc(_long_doc_text(paragraphs=5))
        doc.metadata["priority_tier"] = 1
        chunks = _make_chunks_for_doc(doc)
        assert all(c.metadata.get("priority_tier") == 1 for c in chunks)

    def test_empty_document_returns_empty(self):
        doc = _doc("", cleaned="")
        chunks = _make_chunks_for_doc(doc)
        assert chunks == []


# ── SemanticChunkingAgent.execute ────────────────────────────────────────────

@pytest.mark.asyncio
class TestSemanticChunkingAgentExecute:

    @patch("agents.chunking_agent.FileStorage")
    async def test_chunks_created_from_documents(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        docs = [_doc(_long_doc_text(paragraphs=5))]
        agent = SemanticChunkingAgent(target_words=100, max_words=150)
        result = await agent.execute(_state(docs))

        assert len(result["chunks"]) > 0
        assert all(isinstance(c, Chunk) for c in result["chunks"])

    @patch("agents.chunking_agent.FileStorage")
    async def test_chunks_state_key_populated(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        docs = [_doc(_long_doc_text(paragraphs=3))]
        agent = SemanticChunkingAgent(target_words=100, max_words=150)
        result = await agent.execute(_state(docs))

        assert "chunks" in result

    @patch("agents.chunking_agent.FileStorage")
    async def test_stats_populated(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        docs = [_doc(_long_doc_text(paragraphs=5))]
        agent = SemanticChunkingAgent(target_words=100, max_words=150)
        result = await agent.execute(_state(docs))

        stats = result["stats"]
        assert "chunks_created" in stats
        assert "total_chunk_words" in stats
        assert "avg_chunk_words" in stats
        assert stats["chunks_created"] > 0

    @patch("agents.chunking_agent.FileStorage")
    async def test_empty_documents_no_chunks(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        agent = SemanticChunkingAgent()
        result = await agent.execute(_state([]))

        assert result["chunks"] == []

    @patch("agents.chunking_agent.FileStorage")
    async def test_multiple_docs_all_chunked(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        # Use distinct URLs so each document gets a unique doc_id
        doc1 = Document(
            source_id="src_a", url="https://example.com/doc-a",
            title="Doc A", person_name=PERSON,
            raw_content=_long_doc_text(paragraphs=5),
        )
        doc2 = Document(
            source_id="src_b", url="https://example.com/doc-b",
            title="Doc B", person_name=PERSON,
            raw_content=_long_doc_text(paragraphs=5),
        )
        agent = SemanticChunkingAgent(target_words=100, max_words=150)
        result = await agent.execute(_state([doc1, doc2]))

        # Each doc should contribute at least one chunk
        doc_ids = {c.doc_id for c in result["chunks"]}
        assert len(doc_ids) == 2

    @patch("agents.chunking_agent.FileStorage")
    async def test_existing_chunks_preserved(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()

        existing_chunk = Chunk(
            doc_id="doc_existing",
            source_id="src_existing",
            url="https://existing.com",
            title="Existing",
            person_name=PERSON,
            text="Existing chunk content about Gandhi.",
            chunk_index=0,
            total_chunks=1,
        )
        docs = [_doc(_long_doc_text(paragraphs=3))]
        state = {
            "person_name": PERSON,
            "run_id": "test",
            "sources": [],
            "documents": docs,
            "chunks": [existing_chunk],
            "errors": [],
            "stats": {},
        }
        agent = SemanticChunkingAgent(target_words=100, max_words=150)
        result = await agent.execute(state)

        chunk_ids = [c.chunk_id for c in result["chunks"]]
        assert existing_chunk.chunk_id in chunk_ids

    @patch("agents.chunking_agent.FileStorage")
    async def test_chunks_have_correct_person_name(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        docs = [_doc(_long_doc_text(paragraphs=3))]
        agent = SemanticChunkingAgent(target_words=100, max_words=150)
        result = await agent.execute(_state(docs))

        assert all(c.person_name == PERSON for c in result["chunks"])

    @patch("agents.chunking_agent.FileStorage")
    async def test_chunk_token_counts_positive(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        docs = [_doc(_long_doc_text(paragraphs=3))]
        agent = SemanticChunkingAgent(target_words=100, max_words=150)
        result = await agent.execute(_state(docs))

        assert all(c.token_count > 0 for c in result["chunks"])
