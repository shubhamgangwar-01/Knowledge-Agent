"""
Agent 5 — PDF Agent
=====================
Downloads PDFs and extracts clean text for the chunking pipeline.

Source types this agent handles
────────────────────────────────
  ✅ PDF_DOCUMENT — direct .pdf links
  ✅ BOOK         — archive.org/details/ items (constructs download URL)
  ✅ Any source   — where scrape_error contains "PDFAgent" (redirected by
                    WebScrapingAgent when it received application/pdf content)

Extraction pipeline
────────────────────
  1. PyMuPDF (fitz) — primary: fast, handles most PDFs including scanned images
  2. pdfplumber     — fallback: better for complex table layouts
  3. Mark source.scrape_error if both fail

Archive.org items
──────────────────
  Details pages (https://archive.org/details/IDENTIFIER) link to downloadable
  files.  This agent resolves the first available PDF via the Archive.org
  Metadata API: https://archive.org/metadata/IDENTIFIER

Pipeline state changes
──────────────────────
  IN  : state["sources"]   (all sources; agent filters to PDF_TYPES + redirected)
  OUT : state["documents"] (list[Document] — extracted text + metadata)
        state["sources"]   (scraped / scrape_error flags updated in-place)
"""

from __future__ import annotations

import asyncio
import io
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse

import httpx

from config.settings import get_settings
from core.base_agent import BaseAgent
from models.document import Document
from models.source import Source, SourceType
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)
settings = get_settings()

_EXECUTOR = ThreadPoolExecutor(max_workers=2)

# ── Constants ─────────────────────────────────────────────────────────────────

# Source types this agent processes directly
_PDF_TYPES: frozenset[str] = frozenset({
    SourceType.PDF_DOCUMENT,
    SourceType.BOOK,
})

# If WebScrapingAgent routed a source here, its scrape_error contains this
_REDIRECT_MARKER = "PDFAgent"

# Minimum useful extracted text (characters)
_MIN_CONTENT_CHARS = 500

# Max PDF size to download (50 MB) — prevents runaway downloads for huge books
_MAX_PDF_BYTES = 50 * 1024 * 1024

# Maximum pages to extract per PDF (keeps memory bounded; full books = thousands)
_MAX_PAGES = 300

# Browser-like headers to avoid bot blocks on academic sites
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*;q=0.8",
}


# ── Archive.org URL helpers ───────────────────────────────────────────────────

def _is_archive_org_item(url: str) -> bool:
    return "archive.org/details/" in url


def _archive_identifier(url: str) -> str:
    """Extract the Archive.org item identifier from a details URL."""
    path = urlparse(url).path  # e.g. /details/gandhiautobiography00gand
    parts = [p for p in path.split("/") if p]
    try:
        idx = parts.index("details")
        return parts[idx + 1]
    except (ValueError, IndexError):
        return ""


async def _resolve_archive_pdf_url(identifier: str, client: httpx.AsyncClient) -> str:
    """
    Use the Archive.org Metadata API to find the first PDF file in an item.
    Returns the full download URL, or empty string if none found.
    """
    try:
        resp = await client.get(
            f"https://archive.org/metadata/{identifier}/files",
            timeout=15,
        )
        if resp.status_code != 200:
            return ""
        files = resp.json().get("result", [])
        for f in files:
            name: str = f.get("name", "")
            fmt: str = f.get("format", "").lower()
            if fmt == "pdf" or name.lower().endswith(".pdf"):
                return f"https://archive.org/download/{identifier}/{name}"
    except Exception as exc:
        logger.debug(f"Archive.org metadata lookup failed for {identifier}: {exc}")
    return ""


# ── PDF text extraction (sync — runs in executor) ─────────────────────────────

def _extract_with_pymupdf(pdf_bytes: bytes) -> str:
    """
    Extract text from PDF bytes using PyMuPDF (fitz).
    Returns joined plain text, page-separated by double newlines.
    """
    import fitz  # type: ignore

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[str] = []
    for i, page in enumerate(doc):
        if i >= _MAX_PAGES:
            break
        text = page.get_text("text")
        if text:
            pages.append(text.strip())
    doc.close()
    return "\n\n".join(pages)


def _extract_with_pdfplumber(pdf_bytes: bytes) -> str:
    """
    Extract text from PDF bytes using pdfplumber.
    Used as fallback when PyMuPDF returns empty or very little text.
    """
    import pdfplumber  # type: ignore

    pages: list[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for i, page in enumerate(pdf.pages):
            if i >= _MAX_PAGES:
                break
            text = page.extract_text()
            if text:
                pages.append(text.strip())
    return "\n\n".join(pages)


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Try PyMuPDF; fall back to pdfplumber if text is too short."""
    try:
        text = _extract_with_pymupdf(pdf_bytes)
        if len(text) >= _MIN_CONTENT_CHARS:
            return text
    except Exception as exc:
        logger.debug(f"PyMuPDF extraction failed: {exc}")

    try:
        return _extract_with_pdfplumber(pdf_bytes)
    except Exception as exc:
        raise ValueError(f"Both PDF extractors failed: {exc}") from exc


# ── PDF-specific text cleaning ────────────────────────────────────────────────

# Common header/footer noise patterns in academic/book PDFs
_PAGE_NUM_RE = re.compile(r"^\s*\d+\s*$", re.MULTILINE)
_RUNNING_HEAD_RE = re.compile(r"^.{1,80}\n(?=.{1,80}\n)", re.MULTILINE)


def _clean_pdf_text(text: str) -> str:
    """
    Remove page-number-only lines, normalize whitespace.
    More aggressive than HTML cleaning because PDF text extraction
    often includes headers/footers as stray lines.
    """
    # Remove lines that are purely a page number
    text = _PAGE_NUM_RE.sub("", text)
    # Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Collapse multiple spaces/tabs to a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Strip CRLF
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text.strip()


# ── PDFAgent ──────────────────────────────────────────────────────────────────

class PDFAgent(BaseAgent):
    """
    Downloads and extracts text from PDF sources.
    Adds Document objects to state["documents"].
    """

    agent_name = "pdf_agent"

    def __init__(
        self,
        rate_limiter: DomainRateLimiter | None = None,
        max_pdfs: int = 50,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter)
        self._max_pdfs = max_pdfs
        self._settings = get_settings()

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        sources: list[Source] = state.get("sources", [])
        person_name: str = state.get("person_name", "")
        existing_docs: list[Document] = list(state.get("documents", []))

        # Collect PDF candidates:
        #   a) direct PDF / book sources not yet scraped
        #   b) sources redirected here by WebScrapingAgent
        pdf_sources = [
            s for s in sources
            if not s.scraped and (
                s.source_type in _PDF_TYPES
                or (s.scrape_error and _REDIRECT_MARKER in s.scrape_error)
            )
        ]

        if not pdf_sources:
            logger.info("[pdf_agent] No PDF sources to process")
            return {**state, "documents": existing_docs}

        # Sort by priority tier, cap at max_pdfs
        pdf_sources.sort(key=lambda s: s.metadata.get("priority_tier", 4))
        pdf_sources = pdf_sources[: self._max_pdfs]

        logger.info(f"[pdf_agent] Processing {len(pdf_sources)} PDF sources")

        semaphore = asyncio.Semaphore(3)
        async with httpx.AsyncClient(
            headers=_HEADERS,
            follow_redirects=True,
            timeout=60,
        ) as client:
            tasks = [
                self._process_pdf(src, person_name, client, semaphore)
                for src in pdf_sources
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

        new_docs: list[Document] = [r for r in results if isinstance(r, Document)]

        storage = FileStorage(self._settings.data_dir)
        if new_docs:
            await storage.save_documents(slugify(person_name), existing_docs + new_docs)

        stats = {
            **state.get("stats", {}),
            "pdfs_processed": len(new_docs),
            "pdf_errors": sum(1 for r in results if not isinstance(r, Document)),
        }

        logger.info(f"[pdf_agent] Done: {len(new_docs)}/{len(pdf_sources)} PDFs extracted")
        return {**state, "documents": existing_docs + new_docs, "stats": stats}

    async def _process_pdf(
        self,
        source: Source,
        person_name: str,
        client: httpx.AsyncClient,
        semaphore: asyncio.Semaphore,
    ) -> Document:
        """
        Resolve URL → download PDF → extract text → create Document.
        Updates source.scraped / source.scrape_error in-place.
        Raises on failure.
        """
        async with semaphore:
            try:
                pdf_url, title = await self._resolve_pdf_url(source, client)
                pdf_bytes = await self._download_pdf(pdf_url, client)

                loop = asyncio.get_event_loop()
                raw_text = await loop.run_in_executor(
                    _EXECUTOR, _extract_pdf_text, pdf_bytes
                )
                cleaned = _clean_pdf_text(raw_text)

                if len(cleaned) < _MIN_CONTENT_CHARS:
                    raise ValueError(
                        f"Extracted text too short ({len(cleaned)} chars) — "
                        "may be a scanned image PDF without OCR"
                    )

                doc = Document(
                    source_id=source.source_id,
                    url=source.url,
                    title=title or source.title,
                    person_name=person_name,
                    raw_content=cleaned,
                    metadata={
                        "source_type": source.source_type,
                        "priority_tier": source.metadata.get("priority_tier", 4),
                        "pdf_url": pdf_url,
                        "pdf_bytes": len(pdf_bytes),
                    },
                )
                source.scraped = True
                # Clear any redirect marker set by WebScrapingAgent
                source.scrape_error = None
                logger.debug(
                    f"[pdf_agent] ✓ {doc.word_count} words | {source.url[:60]}"
                )
                return doc

            except Exception as exc:
                source.scrape_error = str(exc)[:200]
                logger.debug(f"[pdf_agent] ✗ {source.url[:60]}: {exc}")
                raise

    async def _resolve_pdf_url(
        self, source: Source, client: httpx.AsyncClient
    ) -> tuple[str, str]:
        """
        Return (download_url, title) for a source.
        For archive.org items, queries the Metadata API to find the PDF file.
        For direct PDF links, passes through unchanged.
        """
        url = source.url
        title = source.title

        if _is_archive_org_item(url):
            identifier = _archive_identifier(url)
            if identifier:
                pdf_url = await _resolve_archive_pdf_url(identifier, client)
                if pdf_url:
                    logger.debug(
                        f"[pdf_agent] archive.org {identifier} → {pdf_url[:70]}"
                    )
                    return pdf_url, title
            raise ValueError(
                f"Could not resolve PDF download URL for archive.org item: {url}"
            )

        # Direct PDF URL or redirected source — use as-is
        return url, title

    async def _download_pdf(
        self, url: str, client: httpx.AsyncClient
    ) -> bytes:
        """
        Stream-download a PDF, enforcing _MAX_PDF_BYTES size limit.
        Returns raw PDF bytes.
        """
        domain = urlparse(url).netloc
        await self._rate_limiter.acquire(domain)

        async with client.stream("GET", url, timeout=120) as resp:
            if resp.status_code != 200:
                raise ValueError(f"HTTP {resp.status_code} downloading PDF: {url}")

            content_type = resp.headers.get("content-type", "")
            if "text/html" in content_type:
                raise ValueError(
                    f"Server returned HTML instead of PDF — "
                    "may be a login wall or redirect: {url}"
                )

            chunks: list[bytes] = []
            total = 0
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                total += len(chunk)
                if total > _MAX_PDF_BYTES:
                    raise ValueError(
                        f"PDF exceeds {_MAX_PDF_BYTES // (1024*1024)} MB limit: {url}"
                    )
                chunks.append(chunk)

        return b"".join(chunks)
