"""
Unit tests for DiscoveryAgent.

Tests use respx to mock all HTTP calls so no real network requests are made.
The DuckDuckGo + arXiv + yt-dlp backends are patched with unittest.mock.
"""

from __future__ import annotations

import pytest
import respx
import httpx
from unittest.mock import AsyncMock, patch, MagicMock

from agents.discovery_agent import DiscoveryAgent

_score_relevance = DiscoveryAgent._score_relevance
from models.source import Source, SourceType, TrustLevel
from utils.helpers import classify_url, is_valid_url


# ── Helpers ───────────────────────────────────────────────────────────────────

PERSON = "Elon Musk"


def _state(person: str = PERSON) -> dict:
    return {
        "person_name": person,
        "run_id": "test-run-001",
        "sources": [],
        "errors": [],
        "stats": {},
    }


# ── URL classification ────────────────────────────────────────────────────────

class TestClassifyUrl:
    def test_wikipedia(self):
        assert classify_url("https://en.wikipedia.org/wiki/Elon_Musk") == SourceType.WIKIPEDIA

    def test_arxiv(self):
        assert classify_url("https://arxiv.org/abs/2301.01234") == SourceType.RESEARCH_PAPER

    def test_youtube(self):
        assert classify_url("https://www.youtube.com/watch?v=abc123") == SourceType.YOUTUBE

    def test_github(self):
        assert classify_url("https://github.com/elonmusk") == SourceType.GITHUB

    def test_news(self):
        assert classify_url("https://www.bloomberg.com/news/articles/x") == SourceType.NEWS_ARTICLE

    def test_pdf(self):
        assert classify_url("https://example.com/report.pdf") == SourceType.PDF_DOCUMENT

    def test_unknown(self):
        assert classify_url("https://somerandomblog.example.com/post") == SourceType.UNKNOWN


# ── URL validation ────────────────────────────────────────────────────────────

class TestIsValidUrl:
    def test_valid_https(self):
        assert is_valid_url("https://example.com") is True

    def test_valid_http(self):
        assert is_valid_url("http://example.com/page") is True

    def test_no_scheme(self):
        assert is_valid_url("example.com") is False

    def test_empty(self):
        assert is_valid_url("") is False


# ── Relevance scoring ─────────────────────────────────────────────────────────

class TestScoreRelevance:
    def test_full_match(self):
        score = DiscoveryAgent._score_relevance("Elon Musk", "Elon Musk Biography", "")
        assert score == 1.0

    def test_partial_match(self):
        score = DiscoveryAgent._score_relevance("Elon Musk", "Elon Tesla News", "")
        assert 0.0 < score < 1.0

    def test_no_match(self):
        score = DiscoveryAgent._score_relevance("Elon Musk", "Random Article", "")
        assert score == 0.0

    def test_case_insensitive(self):
        score = DiscoveryAgent._score_relevance("Elon Musk", "ELON MUSK", "")
        assert score == 1.0


# ── Source model ──────────────────────────────────────────────────────────────

class TestSourceModel:
    def test_source_id_auto_generated(self):
        src = Source(url="https://wikipedia.org/wiki/Test", person_name="Test Person")
        assert src.source_id.startswith("src_")

    def test_trust_level_auto_from_type(self):
        src = Source(
            url="https://en.wikipedia.org/wiki/Elon_Musk",
            source_type=SourceType.WIKIPEDIA,
            person_name="Elon Musk",
        )
        assert src.trust_level == int(TrustLevel.HIGHEST)

    def test_invalid_url_raises(self):
        with pytest.raises(Exception):
            Source(url="not-a-url", person_name="Test")

    def test_trailing_slash_stripped(self):
        src = Source(url="https://example.com/", person_name="Test")
        assert not src.url.endswith("/")


# ── DiscoveryAgent._build_sources ─────────────────────────────────────────────

class TestBuildSources:
    def setup_method(self):
        self.agent = DiscoveryAgent()

    def test_filters_invalid_urls(self):
        raw = [
            {"url": "not-valid", "title": "Bad", "snippet": ""},
            {"url": "https://en.wikipedia.org/wiki/Elon_Musk", "title": "Wiki", "snippet": "Elon Musk"},
        ]
        sources = self.agent._build_sources(raw, "Elon Musk")
        assert len(sources) == 1
        assert sources[0].source_type == SourceType.WIKIPEDIA

    def test_assigns_correct_source_type(self):
        raw = [
            {"url": "https://arxiv.org/abs/2301.01234", "title": "Paper", "snippet": "Elon Musk"},
            {"url": "https://github.com/elonmusk", "title": "GitHub", "snippet": ""},
        ]
        sources = self.agent._build_sources(raw, "Elon Musk")
        types = {s.source_type for s in sources}
        assert SourceType.RESEARCH_PAPER in types
        assert SourceType.GITHUB in types

    def test_relevance_scored(self):
        raw = [
            {"url": "https://bloomberg.com/news", "title": "Elon Musk News", "snippet": "Elon Musk said..."},
        ]
        sources = self.agent._build_sources(raw, "Elon Musk")
        assert sources[0].relevance_score == 1.0

    def test_empty_input(self):
        assert self.agent._build_sources([], "Elon Musk") == []


# ── DiscoveryAgent.execute (integration-style, mocked backends) ───────────────

@pytest.mark.asyncio
class TestDiscoveryAgentExecute:
    """
    Patches all external search backends so execute() can be tested
    without real network calls.
    """

    @patch("agents.discovery_agent._search_duckduckgo", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_wikipedia", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_arxiv", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_github", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_youtube", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_serp", new_callable=AsyncMock)
    async def test_sources_added_to_state(
        self,
        mock_serp, mock_yt, mock_gh, mock_arxiv, mock_wiki, mock_ddg
    ):
        mock_ddg.return_value = [
            {"url": "https://en.wikipedia.org/wiki/Elon_Musk", "title": "Elon Musk", "snippet": "Elon Musk biography"},
            {"url": "https://www.youtube.com/watch?v=abc123", "title": "Elon Musk Interview", "snippet": ""},
        ]
        mock_wiki.return_value = [
            {"url": "https://en.wikipedia.org/wiki/SpaceX", "title": "SpaceX", "snippet": "Elon Musk founded"},
        ]
        mock_arxiv.return_value = []
        mock_gh.return_value = []
        mock_yt.return_value = []
        mock_serp.return_value = []

        agent = DiscoveryAgent()
        result = await agent.execute(_state())

        sources = result["sources"]
        assert len(sources) >= 2
        assert all(isinstance(s, Source) for s in sources)

    @patch("agents.discovery_agent._search_duckduckgo", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_wikipedia", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_arxiv", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_github", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_youtube", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_serp", new_callable=AsyncMock)
    async def test_deduplication(
        self,
        mock_serp, mock_yt, mock_gh, mock_arxiv, mock_wiki, mock_ddg
    ):
        duplicate_url = "https://en.wikipedia.org/wiki/Elon_Musk"
        mock_ddg.return_value = [
            {"url": duplicate_url, "title": "Elon Musk", "snippet": "Elon"},
            {"url": duplicate_url + "/", "title": "Elon Musk", "snippet": "Elon"},  # duplicate with trailing slash
        ]
        mock_wiki.return_value = [{"url": duplicate_url, "title": "Wiki", "snippet": "Elon"}]
        mock_arxiv.return_value = []
        mock_gh.return_value = []
        mock_yt.return_value = []
        mock_serp.return_value = []

        agent = DiscoveryAgent()
        result = await agent.execute(_state())

        urls = [s.url for s in result["sources"]]
        assert len(urls) == len(set(urls)), "Duplicate URLs must be removed"

    @patch("agents.discovery_agent._search_duckduckgo", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_wikipedia", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_arxiv", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_github", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_youtube", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_serp", new_callable=AsyncMock)
    async def test_sorted_by_trust_level(
        self,
        mock_serp, mock_yt, mock_gh, mock_arxiv, mock_wiki, mock_ddg
    ):
        mock_ddg.return_value = [
            {"url": "https://somerandomblog.com/elon", "title": "Blog about Elon", "snippet": "Elon Musk"},
            {"url": "https://en.wikipedia.org/wiki/Elon_Musk", "title": "Wikipedia", "snippet": "Elon Musk"},
            {"url": "https://arxiv.org/abs/2301.00001", "title": "Paper", "snippet": "Elon Musk"},
        ]
        mock_wiki.return_value = []
        mock_arxiv.return_value = []
        mock_gh.return_value = []
        mock_yt.return_value = []
        mock_serp.return_value = []

        agent = DiscoveryAgent()
        result = await agent.execute(_state())

        trust_levels = [s.trust_level for s in result["sources"]]
        assert trust_levels == sorted(trust_levels, reverse=True), "Sources must be sorted by trust desc"

    @patch("agents.discovery_agent._search_duckduckgo", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_wikipedia", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_arxiv", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_github", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_youtube", new_callable=AsyncMock)
    @patch("agents.discovery_agent._search_serp", new_callable=AsyncMock)
    async def test_backend_exception_does_not_crash_pipeline(
        self,
        mock_serp, mock_yt, mock_gh, mock_arxiv, mock_wiki, mock_ddg
    ):
        mock_ddg.side_effect = RuntimeError("DDG is down")
        mock_wiki.return_value = [
            {"url": "https://en.wikipedia.org/wiki/Elon_Musk", "title": "Wiki", "snippet": "Elon Musk"},
        ]
        mock_arxiv.return_value = []
        mock_gh.return_value = []
        mock_yt.return_value = []
        mock_serp.return_value = []

        agent = DiscoveryAgent()
        result = await agent.execute(_state())

        # Pipeline continued despite DDG failure
        assert len(result["sources"]) >= 1
        assert any("discovery" in e for e in result.get("errors", []))
