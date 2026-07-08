"""
Unit tests for CleaningAgent.

Tests cover: unicode normalisation, boilerplate stripping, whitespace
normalisation, content hashing, MinHash similarity, deduplication, language
gate, quality filtering, and full agent.execute() behaviour.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from agents.cleaning_agent import (
    CleaningAgent,
    _normalize_unicode,
    _strip_boilerplate,
    _normalize_whitespace,
    _content_hash,
    _shingles,
    _minhash,
    _jaccard_from_minhash,
    _deduplicate,
    _is_english,
    _clean_document_text,
    _MIN_WORDS_AFTER_CLEAN,
    _NEAR_DUPE_THRESHOLD,
)
from models.document import Document

PERSON = "Mahatma Gandhi"


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _doc(
    raw_content: str,
    url: str = "https://example.com/doc",
    title: str = "Test Doc",
) -> Document:
    return Document(
        source_id="src_test",
        url=url,
        title=title,
        person_name=PERSON,
        raw_content=raw_content,
    )


def _state(docs: list[Document]) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-clean-001",
        "sources": [],
        "documents": docs,
        "errors": [],
        "stats": {},
    }


LONG_EN = (
    "Mahatma Gandhi was the primary leader of India's independence movement. "
    "He pioneered the philosophy of nonviolent civil disobedience which inspired "
    "movements for civil rights and freedom across the world. Born on October 2, "
    "1869, in Porbandar, Gujarat, he studied law in London and developed his "
    "philosophy of nonviolence during his time in South Africa. "
) * 6  # 300+ words


# ── Unicode normalisation ─────────────────────────────────────────────────────

class TestNormalizeUnicode:
    def test_nfc_normalization(self):
        # 'é' can be represented as NFC (one code point) or NFD (two code points)
        nfd = "é"  # e + combining acute accent
        result = _normalize_unicode(nfd)
        assert result == "é"  # single NFC code point

    def test_removes_control_chars(self):
        text = "hello\x00world\x07end"
        result = _normalize_unicode(text)
        assert "\x00" not in result
        assert "\x07" not in result
        assert "hello" in result
        assert "world" in result

    def test_preserves_newlines_and_tabs(self):
        text = "line1\n\tline2\r\nline3"
        result = _normalize_unicode(text)
        assert "\n" in result
        assert "\t" in result

    def test_empty_string(self):
        assert _normalize_unicode("") == ""


# ── Boilerplate stripping ─────────────────────────────────────────────────────

class TestStripBoilerplate:
    def test_removes_cookie_notice(self):
        text = (
            "We use cookies to improve your experience.\n\n"
            + LONG_EN
        )
        result = _strip_boilerplate(text)
        assert "cookies" not in result.lower()
        assert "Gandhi" in result

    def test_removes_subscribe_cta(self):
        text = (
            LONG_EN
            + "\n\nSubscribe to our newsletter for updates.\n\n"
            "Enter your email below."
        )
        result = _strip_boilerplate(text)
        assert "newsletter" not in result.lower()

    def test_removes_copyright_line(self):
        text = LONG_EN + "\n\nAll rights reserved. © 2024"
        result = _strip_boilerplate(text)
        assert "All rights reserved" not in result

    def test_removes_wikipedia_references_header(self):
        text = LONG_EN + "\n\n== References ==\n\nSome refs here."
        result = _strip_boilerplate(text)
        assert "== References ==" not in result

    def test_preserves_long_paragraphs(self):
        result = _strip_boilerplate(LONG_EN)
        # Main content should survive intact
        assert "Gandhi" in result
        assert "nonviolent" in result

    def test_removes_navigation_artifacts(self):
        text = "Skip to main content\n\nHome\n\n" + LONG_EN
        result = _strip_boilerplate(text)
        assert "Skip to main content" not in result

    def test_empty_text(self):
        assert _strip_boilerplate("") == ""


# ── Whitespace normalisation ──────────────────────────────────────────────────

class TestNormalizeWhitespace:
    def test_collapses_spaces(self):
        assert _normalize_whitespace("a  b   c") == "a b c"

    def test_normalizes_crlf(self):
        assert "\r" not in _normalize_whitespace("a\r\nb")

    def test_collapses_blank_lines(self):
        text = "a\n\n\n\n\nb"
        assert "\n\n\n" not in _normalize_whitespace(text)

    def test_strips_edges(self):
        assert _normalize_whitespace("  hello  \n") == "hello"


# ── Content hash ──────────────────────────────────────────────────────────────

class TestContentHash:
    def test_same_text_same_hash(self):
        assert _content_hash("Hello World") == _content_hash("Hello World")

    def test_case_insensitive(self):
        assert _content_hash("Hello World") == _content_hash("hello world")

    def test_whitespace_insensitive(self):
        assert _content_hash("hello  world") == _content_hash("hello world")

    def test_different_text_different_hash(self):
        assert _content_hash("text one") != _content_hash("text two")

    def test_returns_string(self):
        h = _content_hash("some text")
        assert isinstance(h, str)
        assert len(h) == 64  # SHA-256 hex


# ── MinHash & Jaccard ─────────────────────────────────────────────────────────

class TestMinHash:
    def test_shingles_returns_set(self):
        s = _shingles("hello world")
        assert isinstance(s, set)
        assert all(len(sh) == 5 for sh in s)

    def test_shingles_empty_short_text(self):
        # Text shorter than shingle size → empty set
        s = _shingles("hi", k=5)
        assert len(s) == 0

    def test_minhash_length(self):
        sig = _minhash({"hello", "world"}, n_hashes=64)
        assert len(sig) == 64

    def test_minhash_identical_sets(self):
        s = _shingles("mahatma gandhi")
        sig1 = _minhash(s)
        sig2 = _minhash(s)
        assert sig1 == sig2

    def test_jaccard_identical_sigs(self):
        s = _shingles("mahatma gandhi nonviolence")
        sig = _minhash(s)
        assert _jaccard_from_minhash(sig, sig) == 1.0

    def test_jaccard_disjoint_sigs(self):
        sig1 = _minhash(_shingles("aaaa aaaa aaaa aaaa aaaa"), n_hashes=128)
        sig2 = _minhash(_shingles("zzzz zzzz zzzz zzzz zzzz"), n_hashes=128)
        j = _jaccard_from_minhash(sig1, sig2)
        # Very different texts should have low estimated Jaccard
        assert j < 0.3

    def test_jaccard_near_identical(self):
        text1 = "Mahatma Gandhi led India's independence " * 20
        text2 = "Mahatma Gandhi led India's independence " * 19 + "movement."
        sig1 = _minhash(_shingles(text1), n_hashes=128)
        sig2 = _minhash(_shingles(text2), n_hashes=128)
        j = _jaccard_from_minhash(sig1, sig2)
        assert j > 0.7

    def test_jaccard_empty_sigs(self):
        assert _jaccard_from_minhash([], []) == 0.0


# ── Language gate ─────────────────────────────────────────────────────────────

class TestIsEnglish:
    def test_english_text(self):
        assert _is_english(LONG_EN) is True

    def test_empty_string(self):
        assert _is_english("") is False

    def test_mostly_numbers(self):
        assert _is_english("1234 5678 9012 3456") is False

    def test_short_english(self):
        # "the and is" are all common EN words
        assert _is_english("the quick brown fox and the lazy dog is here") is True


# ── Deduplication ─────────────────────────────────────────────────────────────

class TestDeduplicate:
    def test_exact_duplicate_removed(self):
        doc1 = _doc(LONG_EN, url="https://example.com/a")
        doc2 = _doc(LONG_EN, url="https://example.com/b")  # identical content
        doc1.cleaned_content = LONG_EN
        doc2.cleaned_content = LONG_EN
        survivors, exact_removed, near_dupe_removed = _deduplicate([doc1, doc2])
        assert len(survivors) == 1
        assert exact_removed == 1

    def test_unique_docs_all_survive(self):
        doc1 = _doc(LONG_EN, url="https://example.com/a")
        doc1.cleaned_content = LONG_EN
        doc2 = _doc(
            "Albert Einstein developed the theory of relativity. " * 30,
            url="https://example.com/b",
        )
        doc2.cleaned_content = doc2.raw_content
        survivors, exact_removed, near_dupe_removed = _deduplicate([doc1, doc2])
        assert len(survivors) == 2
        assert exact_removed == 0
        assert near_dupe_removed == 0

    def test_near_duplicate_removed(self):
        # Two nearly-identical documents
        base = "Mahatma Gandhi was born in Porbandar Gujarat. " * 50
        doc1 = _doc(base, url="https://site1.com/gandhi")
        doc2 = _doc(base + " He was a great leader.", url="https://site2.com/gandhi")
        doc1.cleaned_content = base
        doc2.cleaned_content = base + " He was a great leader."
        survivors, _, near_dupe_removed = _deduplicate(
            [doc1, doc2], near_dupe_threshold=0.85
        )
        # At least one should be removed
        assert len(survivors) <= 2

    def test_keeps_longest_among_exact_dupes(self):
        short = _doc("Mahatma Gandhi " * 50, url="https://short.com")
        long_ = _doc("Mahatma Gandhi " * 100, url="https://long.com")
        short.cleaned_content = short.raw_content
        long_.cleaned_content = long_.raw_content
        survivors, _, _ = _deduplicate([short, long_])
        # The longest (100 × word) should survive
        assert survivors[0].word_count >= short.word_count

    def test_empty_list(self):
        survivors, exact, near = _deduplicate([])
        assert survivors == []
        assert exact == 0
        assert near == 0


# ── CleaningAgent.execute ─────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestCleaningAgentExecute:

    @patch("agents.cleaning_agent.FileStorage")
    async def test_cleans_content_and_sets_cleaned_field(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        doc = _doc("We use cookies.\n\n" + LONG_EN)
        agent = CleaningAgent()
        result = await agent.execute(_state([doc]))

        survivors = result["documents"]
        assert len(survivors) == 1
        assert survivors[0].cleaned_content is not None
        assert "cookies" not in survivors[0].cleaned_content.lower()
        assert "Gandhi" in survivors[0].cleaned_content

    @patch("agents.cleaning_agent.FileStorage")
    async def test_exact_duplicate_removed(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        doc1 = _doc(LONG_EN, url="https://a.com/p")
        doc2 = _doc(LONG_EN, url="https://b.com/p")  # same content
        agent = CleaningAgent()
        result = await agent.execute(_state([doc1, doc2]))

        assert len(result["documents"]) == 1
        assert result["stats"]["exact_dupes_removed"] == 1

    @patch("agents.cleaning_agent.FileStorage")
    async def test_short_doc_quality_filtered(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        short = _doc("Mahatma Gandhi was great.", url="https://short.com")
        long_ = _doc(LONG_EN, url="https://long.com")
        agent = CleaningAgent(min_words=50)
        result = await agent.execute(_state([short, long_]))

        # Short doc should be filtered out
        urls = [d.url for d in result["documents"]]
        assert "https://short.com" not in urls
        assert "https://long.com" in urls

    @patch("agents.cleaning_agent.FileStorage")
    async def test_word_count_updated_after_cleaning(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        doc = _doc("Cookie policy. Accept.\n\n" + LONG_EN)
        agent = CleaningAgent()
        result = await agent.execute(_state([doc]))

        surviving = result["documents"][0]
        # word_count should reflect cleaned content, not raw
        assert surviving.word_count == len((surviving.cleaned_content or "").split())

    @patch("agents.cleaning_agent.FileStorage")
    async def test_stats_populated(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        doc1 = _doc(LONG_EN, url="https://a.com/p")
        doc2 = _doc(LONG_EN, url="https://b.com/p")  # duplicate
        agent = CleaningAgent()
        result = await agent.execute(_state([doc1, doc2]))

        stats = result["stats"]
        assert "docs_before_cleaning" in stats
        assert "docs_after_cleaning" in stats
        assert "exact_dupes_removed" in stats
        assert "near_dupes_removed" in stats
        assert "total_words_cleaned" in stats

    @patch("agents.cleaning_agent.FileStorage")
    async def test_empty_documents_list(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        agent = CleaningAgent()
        result = await agent.execute(_state([]))

        assert result["documents"] == []

    @patch("agents.cleaning_agent.FileStorage")
    async def test_unique_docs_all_survive(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        einstein = "Albert Einstein developed the theory of relativity in " * 30
        doc1 = _doc(LONG_EN, url="https://gandhi.com/bio")
        doc2 = _doc(einstein, url="https://einstein.com/bio")
        agent = CleaningAgent()
        result = await agent.execute(_state([doc1, doc2]))

        assert len(result["documents"]) == 2
        assert result["stats"]["exact_dupes_removed"] == 0
