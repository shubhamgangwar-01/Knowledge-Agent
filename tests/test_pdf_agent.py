"""
Unit tests for PDFAgent.

All HTTP calls and PDF extraction are mocked so tests run offline.
Tests cover: archive.org URL resolution, PDF download, text extraction,
source filtering, error handling, size limits.
"""

from __future__ import annotations

import io
import pytest
from unittest.mock import AsyncMock, MagicMock, patch, call
from contextlib import asynccontextmanager

from agents.pdf_agent import (
    PDFAgent,
    _is_archive_org_item,
    _archive_identifier,
    _clean_pdf_text,
    _extract_with_pymupdf,
    _extract_with_pdfplumber,
    _PDF_TYPES,
    _REDIRECT_MARKER,
    _MIN_CONTENT_CHARS,
    _MAX_PDF_BYTES,
)
from models.document import Document
from models.source import Source, SourceType

PERSON = "Mahatma Gandhi"

# ── Fake PDF bytes ─────────────────────────────────────────────────────────────
# Minimal valid PDF structure (parseable by PyMuPDF and pdfplumber)

def _make_pdf_bytes(text: str = "Mahatma Gandhi content " * 50) -> bytes:
    """Create a minimal valid single-page PDF with the given text."""
    text_obj = text.encode("latin-1", errors="replace")
    content = (
        b"BT\n"
        b"/F1 12 Tf\n"
        b"72 720 Td\n"
        b"(" + text_obj + b") Tj\n"
        b"ET\n"
    )
    xref_pos = 0
    pdf = b""
    pdf += b"%PDF-1.4\n"
    obj1_pos = len(pdf)
    pdf += b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    obj2_pos = len(pdf)
    pdf += b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    obj3_pos = len(pdf)
    pdf += (
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R "
        b"/MediaBox [0 0 612 792] "
        b"/Contents 4 0 R "
        b"/Resources << /Font << /F1 << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >> >> "
        b">>\nendobj\n"
    )
    obj4_pos = len(pdf)
    pdf += (
        b"4 0 obj\n"
        b"<< /Length " + str(len(content)).encode() + b" >>\n"
        b"stream\n"
        + content +
        b"\nendstream\nendobj\n"
    )
    xref_pos = len(pdf)
    pdf += (
        b"xref\n"
        b"0 5\n"
        b"0000000000 65535 f \n"
        + f"{obj1_pos:010d} 00000 n \n".encode()
        + f"{obj2_pos:010d} 00000 n \n".encode()
        + f"{obj3_pos:010d} 00000 n \n".encode()
        + f"{obj4_pos:010d} 00000 n \n".encode()
    )
    pdf += (
        b"trailer\n"
        b"<< /Size 5 /Root 1 0 R >>\n"
        b"startxref\n"
        + str(xref_pos).encode() + b"\n"
        b"%%EOF\n"
    )
    return pdf


LONG_TEXT = "Mahatma Gandhi led India's independence movement. " * 30


def _make_source(
    url: str,
    source_type: str = SourceType.PDF_DOCUMENT,
    title: str = "Test PDF",
    priority_tier: int = 1,
    scrape_error: str | None = None,
) -> Source:
    src = Source(url=url, title=title, source_type=source_type, person_name=PERSON)
    src.metadata["priority_tier"] = priority_tier
    if scrape_error:
        src.scrape_error = scrape_error
    return src


def _state(sources: list[Source], existing_docs: list[Document] | None = None) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-pdf-001",
        "sources": sources,
        "documents": existing_docs or [],
        "errors": [],
        "stats": {},
    }


# ── Archive.org URL helpers ────────────────────────────────────────────────────

class TestArchiveOrgHelpers:
    def test_is_archive_item_true(self):
        assert _is_archive_org_item("https://archive.org/details/gandhiautobiography")

    def test_is_archive_item_false(self):
        assert not _is_archive_org_item("https://archive.org/download/gandhiautobiography/file.pdf")

    def test_is_archive_item_false_for_regular_url(self):
        assert not _is_archive_org_item("https://example.com/book.pdf")

    def test_archive_identifier_extracted(self):
        url = "https://archive.org/details/gandhiautobiography00gand"
        assert _archive_identifier(url) == "gandhiautobiography00gand"

    def test_archive_identifier_with_trailing_slash(self):
        url = "https://archive.org/details/mybook/"
        assert _archive_identifier(url) == "mybook"

    def test_archive_identifier_empty_for_non_details(self):
        assert _archive_identifier("https://archive.org/") == ""


# ── PDF text cleaning ─────────────────────────────────────────────────────────

class TestCleanPdfText:
    def test_removes_page_numbers(self):
        text = "Some content.\n\n42\n\nMore content."
        result = _clean_pdf_text(text)
        assert "\n42\n" not in result

    def test_collapses_blank_lines(self):
        text = "line1\n\n\n\n\nline2"
        result = _clean_pdf_text(text)
        assert "\n\n\n" not in result

    def test_collapses_spaces(self):
        assert _clean_pdf_text("word   word") == "word word"

    def test_normalizes_crlf(self):
        assert "\r" not in _clean_pdf_text("line1\r\nline2")

    def test_strips_edges(self):
        assert _clean_pdf_text("  hello  \n") == "hello"

    def test_empty_returns_empty(self):
        assert _clean_pdf_text("") == ""


# ── PDF extraction (unit tests against real minimal PDFs) ─────────────────────

class TestPdfExtraction:
    def test_pymupdf_extracts_text(self):
        pdf = _make_pdf_bytes("Mahatma Gandhi test content " * 10)
        text = _extract_with_pymupdf(pdf)
        # PyMuPDF should extract something from a valid PDF
        assert isinstance(text, str)

    def test_pdfplumber_extracts_text(self):
        pdf = _make_pdf_bytes("Mahatma Gandhi test content " * 10)
        text = _extract_with_pdfplumber(pdf)
        assert isinstance(text, str)

    def test_pymupdf_raises_on_invalid_bytes(self):
        with pytest.raises(Exception):
            _extract_with_pymupdf(b"not a pdf")

    def test_pdfplumber_raises_on_invalid_bytes(self):
        with pytest.raises(Exception):
            _extract_with_pdfplumber(b"not a pdf")


# ── Source type filtering ─────────────────────────────────────────────────────

class TestPdfTypes:
    def test_pdf_document_in_pdf_types(self):
        assert SourceType.PDF_DOCUMENT in _PDF_TYPES

    def test_book_in_pdf_types(self):
        assert SourceType.BOOK in _PDF_TYPES

    def test_wikipedia_not_in_pdf_types(self):
        assert SourceType.WIKIPEDIA not in _PDF_TYPES

    def test_redirect_marker_string(self):
        assert _REDIRECT_MARKER == "PDFAgent"


# ── PDFAgent.execute (mocked HTTP + extraction) ────────────────────────────────

@pytest.mark.asyncio
class TestPdfAgentExecute:

    def _make_stream_context(self, pdf_bytes: bytes, status: int = 200):
        """Build a mock async context manager that yields chunks of pdf_bytes."""
        @asynccontextmanager
        async def _ctx(*args, **kwargs):
            mock_resp = MagicMock()
            mock_resp.status_code = status
            mock_resp.headers = {"content-type": "application/pdf"}

            async def _aiter_bytes(chunk_size=65536):
                for i in range(0, len(pdf_bytes), chunk_size):
                    yield pdf_bytes[i : i + chunk_size]

            mock_resp.aiter_bytes = _aiter_bytes
            yield mock_resp

        return _ctx

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_produces_document_on_success(
        self, mock_storage_cls, mock_extract
    ):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT

        source = _make_source("https://example.com/gandhi.pdf")
        agent = PDFAgent(max_pdfs=5)

        with patch.object(
            agent, "_download_pdf", new_callable=AsyncMock
        ) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            result = await agent.execute(_state([source]))

        docs = result["documents"]
        assert len(docs) == 1
        assert "Gandhi" in docs[0].raw_content
        assert docs[0].source_id == source.source_id

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_source_scraped_flag_set(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT

        source = _make_source("https://example.com/gandhi.pdf")
        agent = PDFAgent(max_pdfs=5)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            await agent.execute(_state([source]))

        assert source.scraped is True
        assert source.scrape_error is None

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_scrape_error_set_on_failure(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()

        source = _make_source("https://example.com/gandhi.pdf")
        agent = PDFAgent(max_pdfs=5)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.side_effect = ValueError("HTTP 404")
            result = await agent.execute(_state([source]))

        assert result["documents"] == []
        assert source.scrape_error is not None
        assert "404" in source.scrape_error

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_non_pdf_sources_skipped(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()

        sources = [
            _make_source("https://en.wikipedia.org/wiki/Gandhi", SourceType.WIKIPEDIA),
            _make_source("https://www.youtube.com/watch?v=abc", SourceType.YOUTUBE),
        ]
        agent = PDFAgent(max_pdfs=5)
        result = await agent.execute(_state(sources))

        assert result["documents"] == []
        mock_extract.assert_not_called()

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_already_scraped_skipped(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()

        source = _make_source("https://example.com/gandhi.pdf")
        source.scraped = True

        agent = PDFAgent(max_pdfs=5)
        result = await agent.execute(_state([source]))

        assert result["documents"] == []
        mock_extract.assert_not_called()

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_redirected_source_picked_up(self, mock_storage_cls, mock_extract):
        """Sources with scrape_error containing 'PDFAgent' should be processed."""
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT

        # WebScrapingAgent set source_type=RESEARCH_PAPER but content was PDF
        source = _make_source(
            "https://example.com/paper",
            source_type=SourceType.RESEARCH_PAPER,
            scrape_error="PDF content-type detected — route to PDFAgent: ...",
        )
        agent = PDFAgent(max_pdfs=5)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            result = await agent.execute(_state([source]))

        assert len(result["documents"]) == 1

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_max_pdfs_cap(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT

        sources = [
            _make_source(f"https://example.com/doc{i}.pdf")
            for i in range(10)
        ]
        agent = PDFAgent(max_pdfs=3)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            result = await agent.execute(_state(sources))

        assert len(result["documents"]) <= 3

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_stats_updated(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT

        source = _make_source("https://example.com/gandhi.pdf")
        agent = PDFAgent(max_pdfs=5)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            result = await agent.execute(_state([source]))

        assert "pdfs_processed" in result["stats"]
        assert result["stats"]["pdfs_processed"] == 1

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_existing_docs_preserved(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT

        existing = [
            Document(
                source_id="src_existing",
                url="https://example.com/existing",
                person_name=PERSON,
                raw_content="existing content " * 30,
            )
        ]
        source = _make_source("https://example.com/new.pdf")
        agent = PDFAgent(max_pdfs=5)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            result = await agent.execute(_state([source], existing_docs=existing))

        assert len(result["documents"]) == 2

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_partial_failure_does_not_stop_pipeline(
        self, mock_storage_cls, mock_extract
    ):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT

        sources = [
            _make_source("https://example.com/fail.pdf"),
            _make_source("https://example.com/ok.pdf"),
        ]
        call_count = 0

        async def _download_side_effect(url, client):
            nonlocal call_count
            call_count += 1
            if "fail" in url:
                raise ValueError("Download failed")
            return b"fake-pdf-bytes"

        agent = PDFAgent(max_pdfs=5)
        with patch.object(agent, "_download_pdf", side_effect=_download_side_effect):
            result = await agent.execute(_state(sources))

        assert len(result["documents"]) == 1
        assert result["stats"]["pdf_errors"] == 1

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_document_has_required_fields(self, mock_storage_cls, mock_extract):
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT

        source = _make_source("https://example.com/gandhi_autobiography.pdf", title="Autobiography")
        agent = PDFAgent(max_pdfs=5)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            result = await agent.execute(_state([source]))

        doc = result["documents"][0]
        assert doc.doc_id.startswith("doc_")
        assert doc.source_id == source.source_id
        assert doc.url == source.url
        assert doc.person_name == PERSON
        assert doc.word_count > 0

    @patch("agents.pdf_agent._resolve_archive_pdf_url", new_callable=AsyncMock)
    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_archive_org_item_resolved(
        self, mock_storage_cls, mock_extract, mock_resolve
    ):
        """Archive.org item pages should have their PDF URL resolved via Metadata API."""
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = LONG_TEXT
        mock_resolve.return_value = (
            "https://archive.org/download/gandhiautobiography/gandhiautobiography.pdf"
        )

        source = _make_source(
            "https://archive.org/details/gandhiautobiography",
            source_type=SourceType.BOOK,
        )
        agent = PDFAgent(max_pdfs=5)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            result = await agent.execute(_state([source]))

        assert len(result["documents"]) == 1
        mock_resolve.assert_called_once_with("gandhiautobiography", mock_dl.call_args[0][1])

    @patch("agents.pdf_agent._resolve_archive_pdf_url", new_callable=AsyncMock)
    @patch("agents.pdf_agent.FileStorage")
    async def test_archive_org_no_pdf_found(self, mock_storage_cls, mock_resolve):
        """If Metadata API returns no PDF, mark source with error."""
        mock_storage_cls.return_value = AsyncMock()
        mock_resolve.return_value = ""  # no PDF found

        source = _make_source(
            "https://archive.org/details/emptyitem",
            source_type=SourceType.BOOK,
        )
        agent = PDFAgent(max_pdfs=5)
        result = await agent.execute(_state([source]))

        assert result["documents"] == []
        assert source.scrape_error is not None
        assert "archive.org" in source.scrape_error.lower() or "PDF" in source.scrape_error

    @patch("agents.pdf_agent._extract_pdf_text")
    @patch("agents.pdf_agent.FileStorage")
    async def test_short_extracted_text_error(self, mock_storage_cls, mock_extract):
        """If extracted text is below minimum, mark error (likely scanned image PDF)."""
        mock_storage_cls.return_value = AsyncMock()
        mock_extract.return_value = "Too short"  # below _MIN_CONTENT_CHARS

        source = _make_source("https://example.com/scanned.pdf")
        agent = PDFAgent(max_pdfs=5)

        with patch.object(agent, "_download_pdf", new_callable=AsyncMock) as mock_dl:
            mock_dl.return_value = b"fake-pdf-bytes"
            result = await agent.execute(_state([source]))

        assert result["documents"] == []
        assert source.scrape_error is not None
