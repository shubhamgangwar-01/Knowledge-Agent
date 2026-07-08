"""
Agent 7 — Semantic Chunking Agent
====================================
Splits cleaned documents into semantically coherent chunks sized for
downstream retrieval, knowledge extraction, and QA generation.

Chunking strategy
──────────────────
  1. Split document into paragraphs (double-newline boundaries)
  2. Split paragraphs into sentences (regex; preserves abbreviations)
  3. Greedily merge sentences into chunks until target_words is reached
  4. A chunk that would exceed max_words is flushed and a new one begins
  5. Each chunk carries overlap_words of text from the previous chunk
     as a leading context fragment, clearly delimited
  6. Orphan chunks below min_words are merged into the preceding chunk
     or discarded if there is no predecessor

Chunk sizing defaults
──────────────────────
  target_words  = 400   optimal size for retrieval embedding
  max_words     = 600   hard ceiling before flush
  min_words     = 50    discard tiny trailing fragments
  overlap_words = 50    leading overlap for context continuity

Topic extraction
─────────────────
  First complete sentence of the chunk (≤ 120 chars).
  Falls back to the first 15 words + "…" for very short sentences.

Pipeline state changes
──────────────────────
  IN  : state["documents"] — cleaned Document objects (cleaned_content set)
  OUT : state["chunks"]    — list[Chunk] ready for KnowledgeExtractionAgent
"""

from __future__ import annotations

import re
from typing import Any

from config.settings import get_settings
from core.base_agent import BaseAgent
from models.chunk import Chunk
from models.document import Document
from storage.file_storage import FileStorage
from utils.helpers import count_tokens, slugify
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)
settings = get_settings()

# ── Defaults ──────────────────────────────────────────────────────────────────

_TARGET_WORDS = 400
_MAX_WORDS = 600
_MIN_WORDS = 50
_OVERLAP_WORDS = 50

# Paragraph boundary
_PARA_SPLIT_RE = re.compile(r"\n{2,}")

# Sentence boundary: period/!/? followed by whitespace and a capital letter
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"])")

# Known abbreviations whose trailing period must NOT trigger a sentence split.
# Sorted longest-first so longer forms match before shorter prefixes.
_ABBREVIATIONS: list[str] = sorted([
    "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.",
    "vs.", "etc.", "e.g.", "i.e.", "Fig.", "Vol.", "No.",
    "pp.", "ibid.", "est.", "approx.", "corp.", "inc.", "ltd.",
], key=len, reverse=True)


def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences while preserving common abbreviations.

    Strategy: temporarily replace abbreviation periods with a placeholder,
    split on sentence boundaries, then restore.
    """
    protected = text
    restore: list[tuple[str, str]] = []
    for i, abbrev in enumerate(_ABBREVIATIONS):
        placeholder = f"\x00ABBR{i}\x00"
        if abbrev in protected:
            protected = protected.replace(abbrev, placeholder)
            restore.append((placeholder, abbrev))

    raw = _SENT_BOUNDARY_RE.split(protected.strip())

    result: list[str] = []
    for sent in raw:
        for placeholder, original in restore:
            sent = sent.replace(placeholder, original)
        sent = sent.strip()
        if sent:
            result.append(sent)
    return result


def _split_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs on double-newline boundaries."""
    return [p.strip() for p in _PARA_SPLIT_RE.split(text) if p.strip()]


# ── Topic extraction ──────────────────────────────────────────────────────────

def _extract_topic(text: str, max_chars: int = 120) -> str:
    """Return the first complete sentence, truncated to max_chars."""
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    first = sentences[0]
    if len(first) <= max_chars:
        return first
    words = first.split()
    topic = " ".join(words[:15])
    return topic + "…" if len(words) > 15 else topic


# ── Core chunking algorithm ───────────────────────────────────────────────────

def _chunk_text(
    text: str,
    target_words: int = _TARGET_WORDS,
    max_words: int = _MAX_WORDS,
    min_words: int = _MIN_WORDS,
    overlap_words: int = _OVERLAP_WORDS,
) -> list[str]:
    """
    Split text into overlapping word-count-bounded chunks.

    Algorithm:
      - Collect all sentences from all paragraphs.
      - Fill a buffer until it reaches target_words.
      - Flush when the buffer reaches max_words OR a natural paragraph
        boundary is crossed after at least target_words have accumulated.
      - Prepend the last overlap_words of the previous chunk to the next.
      - Merge or discard trailing orphans below min_words.

    Returns a list of chunk strings (not Chunk objects — caller creates those).
    """
    # Gather sentences paragraph by paragraph, tracking paragraph boundaries
    paragraphs = _split_paragraphs(text)
    # (sentence, is_last_in_paragraph) pairs
    sentence_stream: list[tuple[str, bool]] = []
    for para in paragraphs:
        sents = _split_sentences(para)
        for i, sent in enumerate(sents):
            sentence_stream.append((sent, i == len(sents) - 1))

    if not sentence_stream:
        return []

    chunks: list[str] = []
    buffer: list[str] = []
    buffer_words = 0
    overlap_tail: str = ""  # last overlap_words of previous chunk

    def _flush() -> None:
        nonlocal buffer, buffer_words, overlap_tail
        if not buffer:
            return
        body = " ".join(buffer)
        # Prepend overlap from previous chunk (if any)
        chunk_text = (overlap_tail + " " + body).strip() if overlap_tail else body
        chunks.append(chunk_text)
        # Compute new overlap tail from the buffer (not including the prepended overlap)
        tail_words = body.split()[-overlap_words:] if overlap_words else []
        overlap_tail = " ".join(tail_words)
        buffer = []
        buffer_words = 0

    for sentence, is_para_end in sentence_stream:
        sent_words = len(sentence.split())
        would_exceed_max = buffer_words + sent_words > max_words

        if would_exceed_max and buffer:
            # Flush before adding this sentence
            _flush()

        buffer.append(sentence)
        buffer_words += sent_words

        # Flush at paragraph boundary if we've hit target size
        if is_para_end and buffer_words >= target_words:
            _flush()

    # Flush whatever remains
    if buffer:
        _flush()

    # Merge or discard orphan chunks below min_words
    if len(chunks) > 1 and len(chunks[-1].split()) < min_words:
        # Merge tiny tail into the penultimate chunk
        chunks[-2] = chunks[-2] + " " + chunks[-1]
        chunks.pop()
    elif len(chunks) == 1 and len(chunks[0].split()) < min_words:
        # Single tiny chunk — keep it (better than nothing)
        pass

    return chunks


# ── Chunk assembly ────────────────────────────────────────────────────────────

def _make_chunks_for_doc(
    doc: Document,
    target_words: int = _TARGET_WORDS,
    max_words: int = _MAX_WORDS,
    min_words: int = _MIN_WORDS,
    overlap_words: int = _OVERLAP_WORDS,
) -> list[Chunk]:
    """
    Chunk one document and return a list of Chunk objects.
    Uses doc.cleaned_content if available, falls back to raw_content.
    """
    text = doc.cleaned_content or doc.raw_content
    if not text:
        return []

    raw_chunks = _chunk_text(text, target_words, max_words, min_words, overlap_words)
    if not raw_chunks:
        return []

    total = len(raw_chunks)
    result: list[Chunk] = []
    for i, chunk_text in enumerate(raw_chunks):
        topic = _extract_topic(chunk_text)
        result.append(
            Chunk(
                doc_id=doc.doc_id,
                source_id=doc.source_id,
                url=doc.url,
                title=doc.title,
                person_name=doc.person_name,
                topic=topic,
                text=chunk_text,
                token_count=count_tokens(chunk_text),
                char_count=len(chunk_text),
                chunk_index=i,
                total_chunks=total,
                metadata={
                    **doc.metadata,
                    "doc_word_count": doc.word_count,
                },
            )
        )

    return result


# ── SemanticChunkingAgent ────────────────────────────────────────────────────

class SemanticChunkingAgent(BaseAgent):
    """
    Splits all cleaned documents into overlapping sentence-bounded chunks.
    Writes state["chunks"] and persists to data/chunks/.
    """

    agent_name = "chunking_agent"

    def __init__(
        self,
        rate_limiter: DomainRateLimiter | None = None,
        target_words: int = _TARGET_WORDS,
        max_words: int = _MAX_WORDS,
        min_words: int = _MIN_WORDS,
        overlap_words: int = _OVERLAP_WORDS,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter)
        self._target_words = target_words
        self._max_words = max_words
        self._min_words = min_words
        self._overlap_words = overlap_words
        self._settings = get_settings()

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        docs: list[Document] = state.get("documents", [])
        person_name: str = state.get("person_name", "")
        existing_chunks: list[Chunk] = list(state.get("chunks", []))

        if not docs:
            logger.info("[chunking_agent] No documents to chunk")
            return {**state, "chunks": existing_chunks}

        logger.info(f"[chunking_agent] Chunking {len(docs)} documents")

        all_chunks: list[Chunk] = []
        for doc in docs:
            doc_chunks = _make_chunks_for_doc(
                doc,
                target_words=self._target_words,
                max_words=self._max_words,
                min_words=self._min_words,
                overlap_words=self._overlap_words,
            )
            all_chunks.extend(doc_chunks)

        merged = existing_chunks + all_chunks
        storage = FileStorage(self._settings.data_dir)
        await storage.save_chunks(slugify(person_name), merged)

        total_words = sum(len(c.text.split()) for c in all_chunks)
        stats = {
            **state.get("stats", {}),
            "chunks_created": len(all_chunks),
            "total_chunk_words": total_words,
            "avg_chunk_words": round(total_words / len(all_chunks)) if all_chunks else 0,
        }

        logger.info(
            f"[chunking_agent] {len(all_chunks)} chunks from {len(docs)} docs "
            f"| avg {stats['avg_chunk_words']} words/chunk"
        )
        return {**state, "chunks": merged, "stats": stats}
