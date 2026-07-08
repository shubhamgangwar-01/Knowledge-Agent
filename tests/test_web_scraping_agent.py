"""
Unit tests for WebScrapingAgent.

All HTTP calls are mocked via respx so tests run offline.
Tests cover: extraction helpers, source filtering, concurrency, error handling.
"""

from __future__ import annotations

import pytest
import respx
import httpx
from unittest.mock import AsyncMock, patch, MagicMock

from agents.web_scraping_agent import (
    WebScrapingAgent,
    _extract_with_trafilatura,
    _extract_with_bs4,
    _extract_title_from_html,
    _clean_whitespace,
    _is_wikipedia_url,
    _is_wikisource_url,
    _wiki_title_from_url,
    _SCRAPEABLE,
    _SKIP_TYPES,
)
from models.document import Document
from models.source import Source, SourceType

PERSON = "Mahatma Gandhi"

# ── Sample HTML fixture ───────────────────────────────────────────────────────

SAMPLE_HTML = """
<html>
<head><title>Mahatma Gandhi - Biography</title></head>
<body>
  <nav>Navigation menu</nav>
  <header>Site header</header>
  <article>
    <h1>Mahatma Gandhi</h1>
    <p>Mohandas Karamchand Gandhi was born on October 2, 1869, in Porbandar, Gujarat.</p>
    <p>He led India's independence movement against British colonial rule through nonviolent civil disobedience.</p>
    <p>Gandhi's philosophy of nonviolence, or ahimsa, inspired civil rights movements worldwide.</p>
    <p>He was assassinated on January 30, 1948, in New Delhi.</p>
  </article>
  <footer>Footer content</footer>
  <script>alert('ad')</script>
</body>
</html>
"""

WIKIPEDIA_API_RESPONSE = {
    "query": {
        "pages": {
            "1": {
                "title": "Mahatma Gandhi",
                "extract": (
                    "Mahatma Gandhi was born on 2 October 1869 in Porbandar, a coastal town in present-day Gujarat.\n\n"
                    "He led India's independence movement against British colonial rule through nonviolent civil disobedience.\n\n"
                    "His philosophy of nonviolence, known as ahimsa, influenced many civil rights movements worldwide.\n\n"
                    "Gandhi was educated as a lawyer in London and first employed his nonviolent method of civil disobedience in South Africa.\n\n"
                    "He was assassinated on 30 January 1948 in New Delhi by Nathuram Godse, a Hindu nationalist."
                ),
            }
        }
    }
}


def _make_source(
    url: str,
    source_type: str = SourceType.NEWS_ARTICLE,
    title: str = "Test Source",
    priority_tier: int = 1,
) -> Source:
    src = Source(url=url, title=title, source_type=source_type, person_name=PERSON)
    src.metadata["priority_tier"] = priority_tier
    return src


def _state(sources: list[Source]) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-scrape-001",
        "sources": sources,
        "documents": [],
        "errors": [],
        "stats": {},
    }


# ── URL helpers ───────────────────────────────────────────────────────────────

class TestUrlHelpers:
    def test_is_wikipedia_url_true(self):
        assert _is_wikipedia_url("https://en.wikipedia.org/wiki/Mahatma_Gandhi")

    def test_is_wikipedia_url_false(self):
        assert not _is_wikipedia_url("https://britannica.com/biography/Gandhi")

    def test_is_wikisource_url(self):
        assert _is_wikisource_url("https://en.wikisource.org/wiki/Hind_Swaraj")

    def test_wiki_title_from_url(self):
        assert _wiki_title_from_url("https://en.wikipedia.org/wiki/Mahatma_Gandhi") == "Mahatma_Gandhi"

    def test_wiki_title_with_fragment(self):
        title = _wiki_title_from_url("https://en.wikipedia.org/wiki/Mahatma_Gandhi#Early_life")
        assert title == "Mahatma_Gandhi"

    def test_wiki_title_no_wiki_path(self):
        assert _wiki_title_from_url("https://en.wikipedia.org/") == ""


# ── Extraction helpers ────────────────────────────────────────────────────────

class TestTextExtraction:
    def test_trafilatura_removes_nav_footer(self):
        result = _extract_with_trafilatura(SAMPLE_HTML, "https://example.com/gandhi")
        assert "Navigation menu" not in result
        assert "Site header" not in result
        assert "Footer content" not in result

    def test_trafilatura_keeps_article_text(self):
        result = _extract_with_trafilatura(SAMPLE_HTML, "https://example.com/gandhi")
        # trafilatura should keep substantive paragraph text
        assert "Gandhi" in result or "Mohandas" in result

    def test_bs4_extracts_paragraphs(self):
        result = _extract_with_bs4(SAMPLE_HTML, "https://example.com/gandhi")
        assert "Gandhi" in result
        assert "1869" in result

    def test_bs4_removes_script(self):
        result = _extract_with_bs4(SAMPLE_HTML, "https://example.com/gandhi")
        assert "alert" not in result

    def test_bs4_filters_short_paragraphs(self):
        html = "<html><body><p>Hi</p><p>This is a long enough paragraph about Mahatma Gandhi and his work.</p></body></html>"
        result = _extract_with_bs4(html, "https://example.com")
        assert "Hi" not in result
        assert "Mahatma Gandhi" in result

    def test_extract_title_from_h1(self):
        title = _extract_title_from_html(SAMPLE_HTML)
        assert title == "Mahatma Gandhi"

    def test_extract_title_fallback_to_title_tag(self):
        html = "<html><head><title>Gandhi Bio</title></head><body><p>Text</p></body></html>"
        assert _extract_title_from_html(html) == "Gandhi Bio"

    def test_extract_title_empty_html(self):
        assert _extract_title_from_html("") == ""


# ── Clean whitespace ──────────────────────────────────────────────────────────

class TestCleanWhitespace:
    def test_collapses_blank_lines(self):
        text = "Line 1\n\n\n\n\nLine 2"
        assert _clean_whitespace(text) == "Line 1\n\nLine 2"

    def test_collapses_spaces(self):
        text = "Word   with   spaces"
        assert _clean_whitespace(text) == "Word with spaces"

    def test_strips_leading_trailing(self):
        assert _clean_whitespace("  hello  \n") == "hello"

    def test_normalizes_crlf(self):
        assert "\r" not in _clean_whitespace("line1\r\nline2")


# ── Source type filtering ─────────────────────────────────────────────────────

class TestSourceTypeFiltering:
    def test_youtube_in_skip_types(self):
        assert SourceType.YOUTUBE in _SKIP_TYPES

    def test_pdf_in_skip_types(self):
        assert SourceType.PDF_DOCUMENT in _SKIP_TYPES

    def test_github_in_skip_types(self):
        assert SourceType.GITHUB in _SKIP_TYPES

    def test_wikipedia_scrapeable(self):
        assert SourceType.WIKIPEDIA in _SCRAPEABLE

    def test_news_scrapeable(self):
        assert SourceType.NEWS_ARTICLE in _SCRAPEABLE

    def test_no_overlap_between_skip_and_scrape(self):
        assert _SCRAPEABLE.isdisjoint(_SKIP_TYPES)


# ── WebScrapingAgent.execute (mocked HTTP) ────────────────────────────────────

@pytest.mark.asyncio
class TestWebScrapingAgentExecute:

    @patch("agents.web_scraping_agent._fetch_wikipedia_plaintext", new_callable=AsyncMock)
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_wikipedia_uses_api(self, mock_storage_cls, mock_fetch_wiki):
        mock_storage_cls.return_value = AsyncMock()
        mock_fetch_wiki.return_value = (
            "Mahatma Gandhi",
            WIKIPEDIA_API_RESPONSE["query"]["pages"]["1"]["extract"],
        )

        sources = [_make_source("https://en.wikipedia.org/wiki/Mahatma_Gandhi", SourceType.WIKIPEDIA)]
        agent = WebScrapingAgent(max_documents=5)
        result = await agent.execute(_state(sources))

        docs = result["documents"]
        assert len(docs) == 1
        assert "Gandhi" in docs[0].raw_content
        assert docs[0].source_id == sources[0].source_id
        mock_fetch_wiki.assert_called_once()

    @respx.mock
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_html_page_scraped(self, mock_storage_cls):
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage

        respx.get("https://britannica.com/biography/gandhi").mock(
            return_value=httpx.Response(200, text=SAMPLE_HTML, headers={"content-type": "text/html"})
        )

        sources = [_make_source("https://britannica.com/biography/gandhi", SourceType.NEWS_ARTICLE)]
        agent = WebScrapingAgent(max_documents=5)
        result = await agent.execute(_state(sources))

        docs = result["documents"]
        assert len(docs) == 1
        assert len(docs[0].raw_content) > 50

    @respx.mock
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_youtube_sources_skipped(self, mock_storage_cls):
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage

        sources = [
            _make_source("https://www.youtube.com/watch?v=abc123", SourceType.YOUTUBE),
            _make_source("https://github.com/user/repo", SourceType.GITHUB),
        ]
        agent = WebScrapingAgent(max_documents=10)
        result = await agent.execute(_state(sources))

        # No YouTube / GitHub sources should produce documents
        assert result["documents"] == []

    @respx.mock
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_404_marked_as_error(self, mock_storage_cls):
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage

        respx.get("https://example.com/missing").mock(
            return_value=httpx.Response(404, text="Not Found")
        )

        sources = [_make_source("https://example.com/missing", SourceType.NEWS_ARTICLE)]
        agent = WebScrapingAgent(max_documents=5)
        result = await agent.execute(_state(sources))

        # No document produced
        assert result["documents"] == []
        # Source marked with error
        assert sources[0].scrape_error is not None
        assert "404" in sources[0].scrape_error

    @respx.mock
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_insufficient_content_no_document(self, mock_storage_cls):
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage

        # Page with no real content
        respx.get("https://example.com/empty").mock(
            return_value=httpx.Response(200, text="<html><body><p>Hi</p></body></html>",
                                        headers={"content-type": "text/html"})
        )

        sources = [_make_source("https://example.com/empty", SourceType.NEWS_ARTICLE)]
        agent = WebScrapingAgent(max_documents=5)
        result = await agent.execute(_state(sources))

        assert result["documents"] == []
        assert sources[0].scrape_error is not None

    @respx.mock
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_pdf_content_type_skipped(self, mock_storage_cls):
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage

        respx.get("https://example.com/paper").mock(
            return_value=httpx.Response(200, content=b"%PDF-1.4",
                                        headers={"content-type": "application/pdf"})
        )

        sources = [_make_source("https://example.com/paper", SourceType.RESEARCH_PAPER)]
        agent = WebScrapingAgent(max_documents=5)
        result = await agent.execute(_state(sources))

        assert result["documents"] == []
        assert sources[0].scrape_error is not None
        assert "PDFAgent" in sources[0].scrape_error

    @patch("agents.web_scraping_agent._fetch_wikipedia_plaintext", new_callable=AsyncMock)
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_stats_updated(self, mock_storage_cls, mock_fetch_wiki):
        mock_storage_cls.return_value = AsyncMock()
        mock_fetch_wiki.return_value = (
            "Mahatma Gandhi",
            WIKIPEDIA_API_RESPONSE["query"]["pages"]["1"]["extract"],
        )

        sources = [_make_source("https://en.wikipedia.org/wiki/Mahatma_Gandhi", SourceType.WIKIPEDIA)]
        agent = WebScrapingAgent(max_documents=5)
        result = await agent.execute(_state(sources))

        assert "documents_scraped" in result["stats"]
        assert result["stats"]["documents_scraped"] == 1

    @respx.mock
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_max_documents_cap(self, mock_storage_cls):
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage

        for i in range(10):
            respx.get(f"https://news{i}.example.com/gandhi").mock(
                return_value=httpx.Response(200, text=SAMPLE_HTML,
                                            headers={"content-type": "text/html"})
            )

        sources = [
            _make_source(f"https://news{i}.example.com/gandhi", SourceType.NEWS_ARTICLE)
            for i in range(10)
        ]
        agent = WebScrapingAgent(max_documents=3)  # cap at 3
        result = await agent.execute(_state(sources))

        # At most 3 documents should be produced
        assert len(result["documents"]) <= 3

    @patch("agents.web_scraping_agent._fetch_wikipedia_plaintext", new_callable=AsyncMock)
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_source_scraped_flag_set(self, mock_storage_cls, mock_fetch_wiki):
        mock_storage_cls.return_value = AsyncMock()
        mock_fetch_wiki.return_value = (
            "Mahatma Gandhi",
            WIKIPEDIA_API_RESPONSE["query"]["pages"]["1"]["extract"],
        )

        source = _make_source("https://en.wikipedia.org/wiki/Mahatma_Gandhi", SourceType.WIKIPEDIA)
        agent = WebScrapingAgent(max_documents=5)
        await agent.execute(_state([source]))

        assert source.scraped is True

    @respx.mock
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_already_scraped_sources_skipped(self, mock_storage_cls):
        mock_storage = AsyncMock()
        mock_storage_cls.return_value = mock_storage

        source = _make_source("https://en.wikipedia.org/wiki/Mahatma_Gandhi", SourceType.WIKIPEDIA)
        source.scraped = True  # already done

        agent = WebScrapingAgent(max_documents=5)
        result = await agent.execute(_state([source]))

        assert result["documents"] == []

    @patch("agents.web_scraping_agent._fetch_wikipedia_plaintext", new_callable=AsyncMock)
    @patch("agents.web_scraping_agent.FileStorage")
    async def test_document_has_required_fields(self, mock_storage_cls, mock_fetch_wiki):
        mock_storage_cls.return_value = AsyncMock()
        mock_fetch_wiki.return_value = (
            "Mahatma Gandhi",
            WIKIPEDIA_API_RESPONSE["query"]["pages"]["1"]["extract"],
        )

        source = _make_source("https://en.wikipedia.org/wiki/Mahatma_Gandhi", SourceType.WIKIPEDIA, "Gandhi Wiki")
        agent = WebScrapingAgent(max_documents=5)
        result = await agent.execute(_state([source]))

        doc = result["documents"][0]
        assert doc.doc_id.startswith("doc_")
        assert doc.source_id == source.source_id
        assert doc.url == source.url
        assert doc.person_name == PERSON
        assert len(doc.raw_content) > 0
        assert doc.word_count > 0
