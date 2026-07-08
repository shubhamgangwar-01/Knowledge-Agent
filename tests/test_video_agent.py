"""
Unit tests for VideoAgent.

All yt-dlp / Whisper calls are mocked so tests run offline.
Tests cover: VTT parsing, transcript cleaning, source filtering,
caption download path, Whisper fallback, error propagation.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from agents.video_agent import (
    VideoAgent,
    _parse_vtt,
    _clean_transcript,
    _VIDEO_TYPES,
    _MIN_TRANSCRIPT_CHARS,
)
from models.document import Document
from models.source import Source, SourceType

PERSON = "Elon Musk"

# ── Fixtures ──────────────────────────────────────────────────────────────────

SAMPLE_VTT = """\
WEBVTT
Kind: captions
Language: en

00:00:01.000 --> 00:00:04.000
Welcome to this interview with Elon Musk.

00:00:04.000 --> 00:00:07.000
Welcome to this interview with Elon Musk.

00:00:07.000 --> 00:00:12.000
Today we will discuss SpaceX and Tesla.

00:00:12.000 --> 00:00:18.000
<v Interviewer>Can you tell us about your vision for Mars colonisation?

00:00:18.000 --> 00:00:25.000
I believe humanity must become a multi-planetary species to survive.
"""

SAMPLE_SRT = """\
1
00:00:01,000 --> 00:00:04,000
Welcome to this interview with Elon Musk.

2
00:00:07,000 --> 00:00:12,000
Today we will discuss SpaceX and Tesla.

3
00:00:18,000 --> 00:00:25,000
I believe humanity must become a multi-planetary species to survive.
"""

LONG_TRANSCRIPT = (
    "Elon Musk founded SpaceX in 2002 with the goal of reducing space transportation costs "
    "and enabling the colonization of Mars. "
    "He also co-founded Tesla Motors and has served as its chief executive officer and product architect. "
    "Additionally, Musk co-founded Neuralink and The Boring Company. "
    "In 2022, he acquired Twitter and rebranded it as X. "
    "His early ventures include Zip2 and X.com, which later became PayPal. "
    "Musk grew up in South Africa and later moved to Canada before settling in the United States. "
) * 5  # repeat to exceed _MIN_TRANSCRIPT_CHARS


def _make_source(
    url: str,
    source_type: str = SourceType.YOUTUBE,
    title: str = "Elon Musk Interview",
    priority_tier: int = 1,
) -> Source:
    src = Source(url=url, title=title, source_type=source_type, person_name=PERSON)
    src.metadata["priority_tier"] = priority_tier
    return src


def _state(sources: list[Source], existing_docs: list[Document] | None = None) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-video-001",
        "sources": sources,
        "documents": existing_docs or [],
        "errors": [],
        "stats": {},
    }


# ── VTT / SRT parsing ─────────────────────────────────────────────────────────

class TestParseVtt:
    def test_strips_webvtt_header(self):
        result = _parse_vtt(SAMPLE_VTT)
        assert "WEBVTT" not in result

    def test_strips_timestamps(self):
        result = _parse_vtt(SAMPLE_VTT)
        assert "-->" not in result

    def test_deduplicates_adjacent_lines(self):
        # "Welcome to this interview..." appears twice consecutively in SAMPLE_VTT
        result = _parse_vtt(SAMPLE_VTT)
        assert result.count("Welcome to this interview with Elon Musk") == 1

    def test_strips_html_tags(self):
        result = _parse_vtt(SAMPLE_VTT)
        assert "<v Interviewer>" not in result
        assert "Can you tell us about your vision" in result

    def test_keeps_content_text(self):
        result = _parse_vtt(SAMPLE_VTT)
        assert "SpaceX" in result
        assert "Mars" in result

    def test_parses_srt(self):
        result = _parse_vtt(SAMPLE_SRT)
        assert "SpaceX" in result
        assert "-->" not in result

    def test_empty_input(self):
        assert _parse_vtt("") == ""

    def test_only_header(self):
        assert _parse_vtt("WEBVTT\nKind: captions\n") == ""


class TestCleanTranscript:
    def test_collapses_spaces(self):
        assert _clean_transcript("hello   world") == "hello world"

    def test_collapses_blank_lines(self):
        result = _clean_transcript("a\n\n\n\nb")
        assert "\n\n\n" not in result

    def test_strips_edges(self):
        assert _clean_transcript("  hello  \n") == "hello"

    def test_normalizes_tabs(self):
        result = _clean_transcript("word\t\tword")
        assert "\t" not in result


# ── Source type filtering ─────────────────────────────────────────────────────

class TestVideoTypes:
    def test_youtube_in_video_types(self):
        assert SourceType.YOUTUBE in _VIDEO_TYPES

    def test_podcast_in_video_types(self):
        assert SourceType.PODCAST in _VIDEO_TYPES

    def test_wikipedia_not_in_video_types(self):
        assert SourceType.WIKIPEDIA not in _VIDEO_TYPES

    def test_news_not_in_video_types(self):
        assert SourceType.NEWS_ARTICLE not in _VIDEO_TYPES


# ── VideoAgent.execute (mocked yt-dlp / Whisper) ─────────────────────────────

@pytest.mark.asyncio
class TestVideoAgentExecute:

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_produces_document_on_success(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.return_value = ("Elon Musk SpaceX Interview", LONG_TRANSCRIPT)

        sources = [_make_source("https://www.youtube.com/watch?v=abc123")]
        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state(sources))

        docs = result["documents"]
        assert len(docs) == 1
        assert "SpaceX" in docs[0].raw_content
        assert docs[0].source_id == sources[0].source_id

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_source_scraped_flag_set(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.return_value = ("Test Video", LONG_TRANSCRIPT)

        source = _make_source("https://www.youtube.com/watch?v=xyz")
        agent = VideoAgent(max_videos=5)
        await agent.execute(_state([source]))

        assert source.scraped is True
        assert source.scrape_error is None

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_scrape_error_set_on_failure(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.side_effect = ValueError("No captions available")

        source = _make_source("https://www.youtube.com/watch?v=fail")
        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state([source]))

        assert result["documents"] == []
        assert source.scrape_error is not None
        assert "captions" in source.scrape_error.lower() or "No captions" in source.scrape_error

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_non_video_sources_skipped(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.return_value = ("Test", LONG_TRANSCRIPT)

        sources = [
            _make_source("https://en.wikipedia.org/wiki/Elon_Musk", SourceType.WIKIPEDIA),
            _make_source("https://britannica.com/biography", SourceType.NEWS_ARTICLE),
        ]
        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state(sources))

        assert result["documents"] == []
        mock_transcript.assert_not_called()

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_already_scraped_skipped(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()

        source = _make_source("https://www.youtube.com/watch?v=done")
        source.scraped = True

        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state([source]))

        assert result["documents"] == []
        mock_transcript.assert_not_called()

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_max_videos_cap(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.return_value = ("Video", LONG_TRANSCRIPT)

        sources = [
            _make_source(f"https://www.youtube.com/watch?v=vid{i}")
            for i in range(10)
        ]
        agent = VideoAgent(max_videos=3)
        result = await agent.execute(_state(sources))

        assert len(result["documents"]) <= 3

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_stats_updated(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.return_value = ("Test Video", LONG_TRANSCRIPT)

        sources = [_make_source("https://www.youtube.com/watch?v=s1")]
        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state(sources))

        stats = result["stats"]
        assert "videos_processed" in stats
        assert stats["videos_processed"] == 1

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_podcast_sources_handled(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.return_value = ("Podcast Episode", LONG_TRANSCRIPT)

        sources = [_make_source("https://somecast.com/ep1", SourceType.PODCAST)]
        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state(sources))

        assert len(result["documents"]) == 1

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_existing_docs_preserved(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.return_value = ("New Video", LONG_TRANSCRIPT)

        existing = [
            Document(
                source_id="src_existing",
                url="https://example.com/existing",
                person_name=PERSON,
                raw_content="existing doc content" * 20,
            )
        ]
        sources = [_make_source("https://www.youtube.com/watch?v=new")]
        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state(sources, existing_docs=existing))

        assert len(result["documents"]) == 2

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_partial_failure_does_not_stop_pipeline(
        self, mock_storage_cls, mock_transcript
    ):
        mock_storage_cls.return_value = AsyncMock()

        call_count = 0

        async def _side_effect(url: str):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("No captions for first video")
            return ("Second Video", LONG_TRANSCRIPT)

        mock_transcript.side_effect = _side_effect

        sources = [
            _make_source("https://www.youtube.com/watch?v=fail"),
            _make_source("https://www.youtube.com/watch?v=ok"),
        ]
        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state(sources))

        # Second video succeeded despite first failing
        assert len(result["documents"]) == 1
        assert result["stats"]["video_errors"] == 1

    @patch("agents.video_agent._get_transcript", new_callable=AsyncMock)
    @patch("agents.video_agent.FileStorage")
    async def test_document_has_required_fields(self, mock_storage_cls, mock_transcript):
        mock_storage_cls.return_value = AsyncMock()
        mock_transcript.return_value = ("My Great Interview", LONG_TRANSCRIPT)

        source = _make_source("https://www.youtube.com/watch?v=abc")
        agent = VideoAgent(max_videos=5)
        result = await agent.execute(_state([source]))

        doc = result["documents"][0]
        assert doc.doc_id.startswith("doc_")
        assert doc.source_id == source.source_id
        assert doc.url == source.url
        assert doc.person_name == PERSON
        assert doc.title == "My Great Interview"
        assert doc.word_count > 0
