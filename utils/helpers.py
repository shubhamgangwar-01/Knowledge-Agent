"""General-purpose helpers used across agents."""

import hashlib
import re
from datetime import datetime, UTC
from urllib.parse import urlparse

from models.source import SourceType, TRUST_LEVEL_MAP, TrustLevel


# ── URL classification ──────────────────────────────────────────────────────────

_URL_TYPE_PATTERNS: list[tuple[str, list[str]]] = [
    (SourceType.WIKIPEDIA, ["wikipedia.org/wiki/"]),
    (SourceType.RESEARCH_PAPER, [
        "arxiv.org", "scholar.google.com", "semanticscholar.org",
        "pubmed.ncbi", "researchgate.net", "academia.edu", "jstor.org",
        "sciencedirect.com", "springer.com", "nature.com/articles",
    ]),
    (SourceType.YOUTUBE, ["youtube.com/watch", "youtu.be/"]),
    (SourceType.GITHUB, ["github.com/"]),
    (SourceType.PODCAST, [
        "spotify.com/episode", "podcasts.apple.com", "soundcloud.com",
        "anchor.fm", "buzzsprout.com", "podbean.com",
    ]),
    (SourceType.SOCIAL_MEDIA, [
        "twitter.com/", "x.com/", "linkedin.com/in/",
        "instagram.com/", "facebook.com/",
    ]),
    (SourceType.GOVERNMENT_RECORD, [".gov/", ".gov.uk/", ".gov.au/", ".mil/"]),
    (SourceType.PATENT, [
        "patents.google.com", "patents.justia.com", "lens.org/",
        "espacenet.com", "patentscope.wipo.int",
    ]),
    (SourceType.NEWS_ARTICLE, [
        "bbc.com", "nytimes.com", "theguardian.com", "reuters.com",
        "apnews.com", "bloomberg.com", "wsj.com", "washingtonpost.com",
        "cnbc.com", "techcrunch.com", "wired.com", "forbes.com",
        "businessinsider.com", "theatlantic.com", "time.com",
    ]),
    (SourceType.BOOK, [
        "goodreads.com", "books.google.com", "amazon.com/dp",
        "archive.org/details", "openlibrary.org",
    ]),
    (SourceType.PDF_DOCUMENT, [".pdf"]),
    (SourceType.CONFERENCE_TALK, ["ted.com/talks", "tedx", "conferencetalks"]),
]


def classify_url(url: str) -> str:
    url_lower = url.lower()
    for source_type, patterns in _URL_TYPE_PATTERNS:
        if any(p in url_lower for p in patterns):
            return source_type
    return SourceType.UNKNOWN


def trust_level_for_type(source_type: str) -> int:
    return int(TRUST_LEVEL_MAP.get(source_type, TrustLevel.LOWEST))


# ── Text utilities ──────────────────────────────────────────────────────────────

def slugify(text: str) -> str:
    """Convert text to a filesystem-safe slug."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    return text.strip("-")


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def normalize_url(url: str) -> str:
    """Strip trailing slash and fragment."""
    parsed = urlparse(url)
    return parsed._replace(fragment="").geturl().rstrip("/")


def utcnow() -> datetime:
    return datetime.now(UTC)


def count_tokens(text: str) -> int:
    """Rough token estimate (1 token ≈ 4 chars). Replace with tiktoken if needed."""
    return max(1, len(text) // 4)


# ── Deduplication ───────────────────────────────────────────────────────────────

def deduplicate_urls(urls: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for url in urls:
        normalized = normalize_url(url)
        if normalized not in seen:
            seen.add(normalized)
            result.append(url)
    return result


def is_valid_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
        return parsed.scheme in {"http", "https"} and bool(parsed.netloc)
    except Exception:
        return False
