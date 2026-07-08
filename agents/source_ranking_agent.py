"""
Agent 2 — Source Ranking Agent
===============================
Takes the raw list of Source objects from the Discovery Agent and scores
each one on two independent axes, then combines them into a final ranking.

Scoring axes
────────────
1. trust_score  [0–1]  — How authoritative / reliable is this source?
   Computed from: source_type tier, domain authority signals, TLD signals,
   URL quality penalties (disambiguation, category, affiliate links).

2. relevance_score [0–1]  — How specifically is this source about the target person?
   Computed from: name density in title + snippet, URL name signals,
   primary-source detection (autobiography, collected works, speeches).

Final combined score
────────────────────
   final_score = 0.50 * trust_score + 0.35 * relevance_score + 0.15 * primary_bonus

Priority tiers (for scraping order)
────────────────────────────────────
   Tier 1 (top 10%)  — scrape first, highest confidence
   Tier 2 (10–30%)   — high-quality secondary sources
   Tier 3 (30–60%)   — supporting material
   Tier 4 (60–100%)  — lowest priority; scrape if quota allows

Pipeline state changes
──────────────────────
  IN  : state["sources"]  (unranked, trust_score = 0)
  OUT : state["sources"]  (sorted by final_score desc, scores + tiers set)
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlparse

from core.base_agent import BaseAgent
from models.source import Source, SourceType, TrustLevel
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)


# ── Domain authority table ────────────────────────────────────────────────────
# Scores reflect editorial standards and peer-review / fact-checking rigour.

_DOMAIN_TRUST: dict[str, float] = {
    # Academic / scientific
    "arxiv.org": 0.95,
    "pubmed.ncbi.nlm.nih.gov": 0.97,
    "scholar.google.com": 0.92,
    "semanticscholar.org": 0.90,
    "jstor.org": 0.93,
    "sciencedirect.com": 0.92,
    "springer.com": 0.92,
    "nature.com": 0.96,
    "science.org": 0.96,
    "researchgate.net": 0.85,
    "academia.edu": 0.75,
    # Encyclopedias / reference
    "en.wikipedia.org": 0.90,
    "simple.wikipedia.org": 0.82,
    "britannica.com": 0.92,
    # Primary archives
    "archive.org": 0.93,
    "loc.gov": 0.97,
    "nationalarchives.gov.uk": 0.97,
    # Books
    "goodreads.com": 0.80,
    "books.google.com": 0.85,
    "openlibrary.org": 0.88,
    # News — tier-A
    "reuters.com": 0.90,
    "apnews.com": 0.90,
    "bbc.com": 0.88,
    "bbc.co.uk": 0.88,
    "npr.org": 0.87,
    # News — tier-B
    "nytimes.com": 0.85,
    "washingtonpost.com": 0.85,
    "theguardian.com": 0.84,
    "wsj.com": 0.84,
    "economist.com": 0.87,
    "theatlantic.com": 0.82,
    "time.com": 0.80,
    "newyorker.com": 0.83,
    # News — tier-C
    "bloomberg.com": 0.80,
    "forbes.com": 0.75,
    "cnbc.com": 0.75,
    "businessinsider.com": 0.68,
    "techcrunch.com": 0.72,
    "wired.com": 0.74,
    # Quotes / wikis
    "en.wikiquote.org": 0.88,
    "en.wikisource.org": 0.90,
    "en.wikibooks.org": 0.82,
    # Video
    "youtube.com": 0.60,
    "youtu.be": 0.60,
    "ted.com": 0.80,
    # Podcasts
    "podcasts.apple.com": 0.65,
    "spotify.com": 0.60,
    # Social
    "twitter.com": 0.55,
    "x.com": 0.55,
    "linkedin.com": 0.60,
    # Patents
    "patents.google.com": 0.90,
    "patents.justia.com": 0.88,
    # Code
    "github.com": 0.65,
}

# TLD authority bonuses (added on top of domain score if domain not in table).
# Country-code .gov variants are listed explicitly so gandhiheritageportal.gov.in
# is recognised even though ".gov" alone doesn't match ".gov.in".
_TLD_BONUS: dict[str, float] = {
    ".gov": 0.10,
    ".gov.in": 0.10,
    ".gov.uk": 0.10,
    ".gov.au": 0.10,
    ".gov.ca": 0.10,
    ".gov.sg": 0.10,
    ".gc.ca": 0.10,
    ".edu": 0.08,
    ".ac.uk": 0.08,
    ".ac.in": 0.06,
    ".org": 0.03,
}

# URL patterns that signal lower quality — applied as penalties
_URL_PENALTY_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"/wiki/Special:", re.I), -0.40),       # Wikipedia special pages
    (re.compile(r"/wiki/Category:", re.I), -0.35),      # Wikipedia category pages
    (re.compile(r"/wiki/Portal:", re.I), -0.30),        # Wikipedia portals
    (re.compile(r"/wiki/Talk:", re.I), -0.50),          # Talk pages
    (re.compile(r"/wiki/.*disambiguation", re.I), -0.40),
    (re.compile(r"\?ref=|&ref=|affiliate|promo", re.I), -0.30),
    (re.compile(r"/tag/|/tags/|/topic/|/category/", re.I), -0.15),
    (re.compile(r"#comment|/comments/", re.I), -0.25),
]

# Signals in title/snippet that a source is a primary document
_PRIMARY_SOURCE_SIGNALS: list[str] = [
    "autobiography",
    "collected works",
    "complete works",
    "my experiments with truth",
    "hind swaraj",
    "selected writings",
    "letters of",
    "speeches of",
    "official website",
    "gov.in",
    "gov.uk",
    "official statement",
    "press release",
    "primary source",
    "archives",
    "manuscript",
    "original text",
    "verbatim",
    "full transcript",
    "wikisource",
]


# ── Scoring functions ─────────────────────────────────────────────────────────

def _domain_trust_score(url: str) -> float:
    """Returns a [0, 1] domain-level authority score."""
    try:
        parsed = urlparse(url)
        hostname = parsed.netloc.lower().lstrip("www.")

        # Exact match
        if hostname in _DOMAIN_TRUST:
            return _DOMAIN_TRUST[hostname]

        # Subdomain match (e.g. en.wikipedia.org matches wikipedia.org)
        for domain, score in _DOMAIN_TRUST.items():
            if hostname.endswith("." + domain) or hostname == domain:
                return score

        # TLD bonus on a neutral base — check longest suffix first to avoid
        # ".gov" matching before ".gov.in" does.
        base = 0.40
        for tld in sorted(_TLD_BONUS, key=len, reverse=True):
            if hostname.endswith(tld):
                return min(1.0, base + _TLD_BONUS[tld])

        return base
    except Exception:
        return 0.30


def _type_trust_score(source_type: str) -> float:
    """Maps SourceType → base trust float."""
    mapping: dict[str, float] = {
        SourceType.OFFICIAL_WEBSITE: 0.95,
        SourceType.WIKIPEDIA: 0.88,
        SourceType.RESEARCH_PAPER: 0.93,
        SourceType.BOOK: 0.90,
        SourceType.GOVERNMENT_RECORD: 0.97,
        SourceType.PATENT: 0.88,
        SourceType.NEWS_ARTICLE: 0.78,
        SourceType.INTERVIEW: 0.82,
        SourceType.CONFERENCE_TALK: 0.80,
        SourceType.PDF_DOCUMENT: 0.80,
        SourceType.PUBLIC_SPEECH: 0.85,
        SourceType.YOUTUBE: 0.55,
        SourceType.PODCAST: 0.55,
        SourceType.SOCIAL_MEDIA: 0.50,
        SourceType.GITHUB: 0.55,
        SourceType.COMPANY_PAGE: 0.75,
        SourceType.BLOG: 0.35,
        SourceType.UNKNOWN: 0.25,
    }
    return mapping.get(source_type, 0.25)


def _url_penalty(url: str) -> float:
    """Returns a negative penalty (or 0.0) for known low-quality URL patterns."""
    total = 0.0
    for pattern, penalty in _URL_PENALTY_PATTERNS:
        if pattern.search(url):
            total += penalty
    return max(-0.60, total)  # cap total penalty


def _relevance_score(source: Source, person_name: str) -> float:
    """
    Multi-signal relevance score [0, 1].
    Measures how specifically this source is about the target person.
    """
    tokens = re.findall(r"\w+", person_name.lower())
    if not tokens:
        return 0.0

    title = (source.title or "").lower()
    snippet = (source.metadata.get("snippet") or "").lower()
    url = source.url.lower()
    combined_text = f"{title} {snippet} {url}"

    # Token hit rate
    hits = sum(1 for t in tokens if t in combined_text)
    token_score = hits / len(tokens)

    # Title is worth more than snippet — re-score title alone
    title_hits = sum(1 for t in tokens if t in title)
    title_score = title_hits / len(tokens)

    # URL name signal (slug contains person name tokens)
    url_path = urlparse(source.url).path.lower().replace("-", " ").replace("_", " ")
    url_hits = sum(1 for t in tokens if t in url_path)
    url_score = url_hits / len(tokens)

    combined = (0.40 * title_score + 0.35 * token_score + 0.25 * url_score)
    return round(min(1.0, combined), 3)


def _primary_source_bonus(source: Source, person_name: str) -> float:
    """
    Returns a [0, 1] bonus for sources that are primary documents
    (autobiographies, collected works, official speeches, government records).
    """
    text = (
        (source.title or "") + " " +
        (source.metadata.get("snippet") or "") + " " +
        source.url
    ).lower()

    # Count total occurrences across all signals (a signal in both title and URL
    # counts twice, indicating stronger evidence of primary-source status).
    matches = sum(text.count(signal) for signal in _PRIMARY_SOURCE_SIGNALS if signal in text)

    if source.source_type == SourceType.GOVERNMENT_RECORD:
        matches += 2

    # Wikisource has verified primary texts
    if "wikisource.org" in source.url.lower():
        matches += 3

    return min(1.0, matches * 0.20)


def _compute_final_score(
    trust: float,
    relevance: float,
    primary: float,
) -> float:
    return round(0.50 * trust + 0.35 * relevance + 0.15 * primary, 4)


def _priority_tier(rank: int, total: int) -> int:
    """Assigns 1–4 tier based on position in the ranked list."""
    fraction = rank / max(total, 1)
    if fraction < 0.10:
        return 1
    if fraction < 0.30:
        return 2
    if fraction < 0.60:
        return 3
    return 4


# ── SourceRankingAgent ────────────────────────────────────────────────────────

class SourceRankingAgent(BaseAgent):
    """
    Agent 2 / 10 — Scores and reranks all discovered sources.

    Pipeline state changes:
      IN  : state["sources"]  (unranked Source list from DiscoveryAgent)
      OUT : state["sources"]  (fully ranked; trust_score + relevance_score set)
    """

    agent_name = "source_ranking_agent"

    def __init__(self, rate_limiter: DomainRateLimiter | None = None) -> None:
        super().__init__(rate_limiter)

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        sources: list[Source] = state.get("sources", [])
        person_name: str = state["person_name"]

        if not sources:
            self._logger.warning("No sources to rank")
            return state

        self._logger.info(f"Ranking {len(sources)} sources for '{person_name}'")

        scored: list[tuple[float, Source]] = []

        for source in sources:
            # ── 1. Trust score ────────────────────────────────────────────────
            type_trust = _type_trust_score(source.source_type)
            domain_trust = _domain_trust_score(source.url)
            url_pen = _url_penalty(source.url)

            # Blend type and domain trust, then apply URL penalty
            raw_trust = (0.50 * type_trust + 0.50 * domain_trust) + url_pen
            trust = round(max(0.0, min(1.0, raw_trust)), 3)

            # ── 2. Relevance score ────────────────────────────────────────────
            relevance = _relevance_score(source, person_name)

            # ── 3. Primary-source bonus ───────────────────────────────────────
            primary = _primary_source_bonus(source, person_name)

            # ── 4. Final score ────────────────────────────────────────────────
            final = _compute_final_score(trust, relevance, primary)

            # Persist scores back into the Source object
            source.trust_score = trust
            source.relevance_score = relevance
            source.metadata["primary_bonus"] = primary
            source.metadata["final_score"] = final

            scored.append((final, source))

        # Sort descending by final score
        scored.sort(key=lambda x: x[0], reverse=True)
        ranked: list[Source] = [src for _, src in scored]

        # Assign priority tiers
        total = len(ranked)
        for i, src in enumerate(ranked):
            src.metadata["priority_tier"] = _priority_tier(i, total)

        # Log a breakdown by tier
        tier_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for src in ranked:
            tier_counts[src.metadata["priority_tier"]] += 1

        self._logger.info(
            f"Tier breakdown: T1={tier_counts[1]} T2={tier_counts[2]} "
            f"T3={tier_counts[3]} T4={tier_counts[4]}"
        )

        state["sources"] = ranked
        state["stats"] = {
            **state.get("stats", {}),
            "sources_ranked": total,
            "tier_breakdown": {str(k): v for k, v in tier_counts.items()},
            "top_source": ranked[0].url if ranked else "",
        }

        return state
