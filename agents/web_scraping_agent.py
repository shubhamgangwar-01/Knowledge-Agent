"""
Agent 3 — Web Scraping Agent
==============================
Downloads pages and extracts clean readable text.

Extraction priority per URL
────────────────────────────
  Wikipedia pages  → MediaWiki action API (plain text, no HTML noise)
  Everything else  → trafilatura (boilerplate/ad/nav removal)
                     ↳ BeautifulSoup fallback (raw <p> text)

Source types this agent handles
────────────────────────────────
  ✅ WIKIPEDIA, RESEARCH_PAPER, BOOK, NEWS_ARTICLE, BLOG, INTERVIEW,
     CONFERENCE_TALK, OFFICIAL_WEBSITE, GOVERNMENT_RECORD, COMPANY_PAGE,
     PUBLIC_SPEECH, PATENT, SOCIAL_MEDIA, UNKNOWN

Routed to dedicated agents (skipped here)
──────────────────────────────────────────
  ⏩ YOUTUBE  / PODCAST  → VideoAgent (Agent 4)
  ⏩ PDF_DOCUMENT        → PDFAgent   (Agent 5)
  ⏩ GITHUB              → low narrative content, skipped

Pipeline state changes
──────────────────────
  IN  : state["sources"]   (ranked by SourceRankingAgent)
  OUT : state["documents"] (list[Document] — cleaned text + metadata)
        state["sources"]   (scraped / scrape_error flags updated)
"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any
from urllib.parse import quote, quote_plus, urlparse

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

# ── Constants ─────────────────────────────────────────────────────────────────

# Source types this agent scrapes
_SCRAPEABLE: frozenset[str] = frozenset({
    SourceType.OFFICIAL_WEBSITE,
    SourceType.WIKIPEDIA,
    SourceType.BOOK,
    SourceType.RESEARCH_PAPER,
    SourceType.NEWS_ARTICLE,
    SourceType.BLOG,
    SourceType.INTERVIEW,
    SourceType.CONFERENCE_TALK,
    SourceType.GOVERNMENT_RECORD,
    SourceType.COMPANY_PAGE,
    SourceType.PUBLIC_SPEECH,
    SourceType.PATENT,
    SourceType.SOCIAL_MEDIA,
    SourceType.UNKNOWN,
})

# Source types handled by dedicated downstream agents
_SKIP_TYPES: frozenset[str] = frozenset({
    SourceType.YOUTUBE,
    SourceType.PODCAST,
    SourceType.PDF_DOCUMENT,
    SourceType.GITHUB,
})

# Minimum useful content length (characters)
_MIN_CONTENT_CHARS = 200

# HTTP headers that mimic a regular browser to avoid bot blocks
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
}


# ── Extraction helpers ────────────────────────────────────────────────────────

def _is_wikipedia_url(url: str) -> bool:
    return "wikipedia.org" in url.lower()


def _is_wikisource_url(url: str) -> bool:
    return "wikisource.org" in url.lower()


def _wiki_title_from_url(url: str) -> str:
    """Extract the article title from a Wikipedia or Wikisource URL."""
    path = urlparse(url).path
    if "/wiki/" in path:
        return path.split("/wiki/", 1)[1].split("#")[0]
    return ""


async def _fetch_wikipedia_plaintext(title: str, client: httpx.AsyncClient) -> tuple[str, str]:
    """
    Uses the MediaWiki action API to get the full article as plain text.
    Returns (title, content). Much cleaner than scraping the HTML.
    """
    api = (
        "https://en.wikipedia.org/w/api.php"
        f"?action=query&titles={quote_plus(title)}"
        "&prop=extracts&explaintext=true&exsectionformat=plain"
        "&format=json&origin=*"
    )
    resp = await client.get(api, timeout=30, headers=_HEADERS)
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    for page in pages.values():
        extracted = page.get("extract", "")
        page_title = page.get("title", title)
        if extracted:
            return page_title, extracted
    return title, ""


async def _fetch_wikisource_plaintext(title: str, client: httpx.AsyncClient) -> tuple[str, str]:
    """Uses the Wikisource MediaWiki API for primary text documents."""
    api = (
        "https://en.wikisource.org/w/api.php"
        f"?action=query&titles={quote_plus(title)}"
        "&prop=extracts&explaintext=true&exsectionformat=plain"
        "&format=json&origin=*"
    )
    resp = await client.get(api, timeout=30, headers=_HEADERS)
    resp.raise_for_status()
    pages = resp.json().get("query", {}).get("pages", {})
    for page in pages.values():
        extracted = page.get("extract", "")
        page_title = page.get("title", title)
        if extracted:
            return page_title, extracted
    return title, ""


async def _fetch_html(url: str, client: httpx.AsyncClient) -> tuple[int, str, str]:
    """
    Fetches the raw HTML for a URL.
    Returns (status_code, final_url, html_text).
    Raises on non-recoverable errors.
    """
    resp = await client.get(url, timeout=settings.request_timeout, headers=_HEADERS)
    final_url = str(resp.url)
    content_type = resp.headers.get("content-type", "")

    # Redirect to PDFAgent if server sends a PDF
    if "application/pdf" in content_type:
        raise ValueError(f"PDF content-type detected — route to PDFAgent: {url}")

    return resp.status_code, final_url, resp.text


def _extract_with_trafilatura(html: str, url: str) -> str:
    """Primary extractor — removes navigation, ads, boilerplate."""
    try:
        import trafilatura

        result = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_precision=False,  # favor recall for dataset purposes
            deduplicate=True,
        )
        return result or ""
    except Exception as e:
        logger.debug(f"trafilatura failed for {url}: {e}")
        return ""


def _extract_with_bs4(html: str, url: str) -> str:
    """
    Fallback extractor: strip scripts/styles, collect all <p> text.
    Good enough for structured pages that trafilatura misses.
    """
    try:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")

        # Remove noise elements
        for tag in soup(["script", "style", "nav", "header", "footer",
                         "aside", "form", "noscript", "iframe"]):
            tag.decompose()

        # Collect paragraph text
        paragraphs = [
            p.get_text(separator=" ", strip=True)
            for p in soup.find_all("p")
            if len(p.get_text(strip=True)) > 40
        ]
        return "\n\n".join(paragraphs)
    except Exception as e:
        logger.debug(f"bs4 fallback failed for {url}: {e}")
        return ""


def _extract_title_from_html(html: str) -> str:
    """Best-effort title extraction from raw HTML."""
    try:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")
        # Prefer <h1>, then <title>
        h1 = soup.find("h1")
        if h1:
            return h1.get_text(strip=True)
        title_tag = soup.find("title")
        if title_tag:
            return title_tag.get_text(strip=True)
    except Exception:
        pass
    return ""


def _clean_whitespace(text: str) -> str:
    """Normalize line endings and collapse excessive blank lines."""
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ── WebScrapingAgent ──────────────────────────────────────────────────────────

class WebScrapingAgent(BaseAgent):
    """
    Agent 3 / 10 — Downloads and extracts clean text from web sources.

    Concurrency: bounded by settings.max_concurrent_requests (default 10).
    Rate limits: per-domain token bucket via DomainRateLimiter.

    Pipeline state changes:
      IN  : state["sources"]   (ranked)
      OUT : state["documents"] (list[Document])
    """

    agent_name = "web_scraping_agent"

    def __init__(
        self,
        rate_limiter: DomainRateLimiter | None = None,
        max_documents: int | None = None,
    ) -> None:
        super().__init__(rate_limiter)
        self._settings = get_settings()
        # Default: scrape T1 + T2 (about 30% of sources). Override via max_documents.
        self._max_documents = max_documents or 200

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        sources: list[Source] = state.get("sources", [])
        person_name: str = state["person_name"]
        person_slug = slugify(person_name)
        storage = FileStorage(self._settings.data_dir)

        # Filter to scrapeable types only
        to_scrape = [
            s for s in sources
            if s.source_type in _SCRAPEABLE and not s.scraped
        ]

        # Prioritize by tier (already sorted, but make explicit)
        to_scrape.sort(key=lambda s: s.metadata.get("priority_tier", 4))

        # Apply cap
        to_scrape = to_scrape[: self._max_documents]

        self._logger.info(
            f"Scraping {len(to_scrape)} sources for '{person_name}' "
            f"(skipped {len(sources) - len(to_scrape)} non-scrapeable / already done)"
        )

        documents: list[Document] = []
        semaphore = asyncio.Semaphore(self._settings.max_concurrent_requests)

        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=self._settings.request_timeout,
            headers=_HEADERS,
        ) as client:
            async def _bounded_scrape(source: Source):
                async with semaphore:
                    domain = urlparse(source.url).netloc
                    await self._rate_limiter.acquire(domain)
                    return await self._scrape_one(source, person_name, client)

            results = await asyncio.gather(
                *[_bounded_scrape(s) for s in to_scrape],
                return_exceptions=True,
            )

        # Collect results, update source flags
        ok = 0
        for source, result in zip(to_scrape, results):
            if isinstance(result, Document):
                source.scraped = True
                documents.append(result)
                ok += 1
            else:
                err = str(result) if isinstance(result, Exception) else "unknown error"
                source.scraped = True
                source.scrape_error = err[:200]
                self._logger.debug(f"Scrape failed [{source.url[:60]}]: {err[:100]}")

        # Save documents immediately so nothing is lost if later stages fail
        if documents:
            await storage.save_documents(person_slug, documents)

        self._logger.success(
            f"Scraped {ok}/{len(to_scrape)} sources → {ok} documents"
        )

        state["documents"] = state.get("documents", []) + documents
        state["stats"] = {
            **state.get("stats", {}),
            "documents_scraped": ok,
            "scrape_errors": len(to_scrape) - ok,
        }
        return state

    async def _scrape_one(
        self,
        source: Source,
        person_name: str,
        client: httpx.AsyncClient,
    ) -> Document:
        """Scrape a single source and return a Document. Raises on failure."""
        url = source.url
        title = source.title or url
        content = ""

        # ── Wikipedia / Wikisource: use the plain-text API ────────────────────
        if _is_wikipedia_url(url):
            wiki_title = _wiki_title_from_url(url)
            if wiki_title:
                page_title, content = await _fetch_wikipedia_plaintext(wiki_title, client)
                if page_title:
                    title = page_title

        elif _is_wikisource_url(url):
            wiki_title = _wiki_title_from_url(url)
            if wiki_title:
                page_title, content = await _fetch_wikisource_plaintext(wiki_title, client)
                if page_title:
                    title = page_title

        # ── Everything else: fetch HTML and extract ───────────────────────────
        if not content:
            status, final_url, html = await _fetch_html(url, client)

            if status == 404:
                raise ValueError(f"404 Not Found")
            if status == 403:
                raise ValueError(f"403 Forbidden (bot protection)")
            if status >= 400:
                raise ValueError(f"HTTP {status}")

            # Prefer trafilatura; fall back to bs4
            content = _extract_with_trafilatura(html, final_url)
            if not content or len(content) < _MIN_CONTENT_CHARS:
                content = _extract_with_bs4(html, final_url)

            # Try to get a better title from the actual page
            page_title = _extract_title_from_html(html)
            if page_title and len(page_title) > len(source.title or ""):
                title = page_title

        if not content or len(content.strip()) < _MIN_CONTENT_CHARS:
            raise ValueError(f"Insufficient content extracted ({len(content)} chars)")

        content = _clean_whitespace(content)

        return Document(
            source_id=source.source_id,
            url=url,
            title=title,
            person_name=person_name,
            raw_content=content,
            metadata={
                "source_type": source.source_type,
                "trust_score": source.trust_score,
                "priority_tier": source.metadata.get("priority_tier", 4),
                "final_score": source.metadata.get("final_score", 0.0),
            },
        )
