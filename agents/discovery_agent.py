"""
Agent 1 — Discovery Agent
=========================
Discovers every publicly available source about a target person.

Search backends (all run in parallel, failures are non-fatal):
  1. DuckDuckGo      — broad web search, no API key needed (sync DDGS in executor)
  2. Wikipedia       — REST summary API + related links via MediaWiki API
  3. arXiv           — papers authored by OR about the person
  4. GitHub          — public profiles / substantive repositories only
  5. YouTube         — interviews, talks, documentaries (API or yt-dlp fallback)
  6. SerpAPI         — Google results (optional, requires SERP_API_KEY)
  7. Wikiquote        — attributed quotes (no API key)
  8. Internet Archive — historical documents, books, speeches

Output added to state["sources"] as a deduplicated list of Source objects,
sorted descending by (trust_level, relevance_score).
"""

from __future__ import annotations

import asyncio
import re
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import quote_plus, urlparse

import httpx

# Wikipedia (and many media wikis) return 403 without a proper User-Agent.
_WIKI_UA = "AgenticDatasetGen/1.0 (persona-dataset-builder; contact: admin@example.com)"
_WIKI_HEADERS = {"User-Agent": _WIKI_UA}

from config.settings import get_settings
from core.base_agent import BaseAgent
from models.source import Source, SourceType, TRUST_LEVEL_MAP, TrustLevel
from utils.helpers import classify_url, is_valid_url, normalize_url
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)
settings = get_settings()

# Shared executor so all sync-in-thread calls share a bounded pool
_EXECUTOR = ThreadPoolExecutor(max_workers=4)

# ── Search query templates ────────────────────────────────────────────────────

_QUERY_TEMPLATES: list[str] = [
    "{name}",
    "{name} biography",
    "{name} early life education",
    "{name} interview transcript",
    "{name} speech",
    "{name} TED talk",
    "{name} conference keynote",
    "{name} research paper",
    "{name} podcast episode",
    "{name} book author",
    "{name} quotes philosophy",
    "{name} company founded",
    "{name} achievements awards",
    "{name} patents inventions",
    "{name} career timeline",
    "{name} documentary film",
    "{name} Wikipedia biography",
    "{name} profile Forbes Bloomberg",
    "{name} government record",
    "{name} writings letters",
]


def _make_queries(person_name: str) -> list[str]:
    return [t.format(name=person_name) for t in _QUERY_TEMPLATES]


# ── GitHub quality filter ─────────────────────────────────────────────────────
# Repos whose names/descriptions match these are clearly student tribute pages
# with no factual content about the person.
_GITHUB_JUNK_PATTERNS: re.Pattern = re.compile(
    r"tribute[-_]?page|codingidol|webdev[-_]?task|oibgrip|internship|"
    r"bootcamp|assignment|freecodecamp|fcc[-_]project|responsive[-_]design",
    re.IGNORECASE,
)


def _is_useful_github_repo(repo: dict) -> bool:
    name = (repo.get("name") or repo.get("full_name") or "").lower()
    desc = (repo.get("description") or "").lower()
    topics = repo.get("topics", [])
    stars = repo.get("stargazers_count", 0)

    # Skip obvious junk
    if _GITHUB_JUNK_PATTERNS.search(name) or _GITHUB_JUNK_PATTERNS.search(desc):
        return False

    # Require at least 5 stars OR a topic that signals real content
    substantive_topics = {"biography", "history", "writings", "collected-works", "quotes"}
    if stars >= 5 or any(t in substantive_topics for t in topics):
        return True

    # Also keep repos where the description is non-trivial
    if len(desc) > 40 and stars >= 2:
        return True

    return False


# ── Individual search backends ────────────────────────────────────────────────

async def _search_duckduckgo(
    person_name: str,
    max_results_per_query: int = 10,
) -> list[dict[str, str]]:
    """
    DDGS v8 is synchronous — run it in a thread-pool executor so we don't
    block the event loop. Fires all queries sequentially inside the thread.
    """
    try:
        try:
            from ddgs import DDGS          # new package name (v8+)
        except ImportError:
            from duckduckgo_search import DDGS  # legacy name
    except ImportError:
        logger.warning("ddgs / duckduckgo-search not installed; skipping DDG search")
        return []

    def _sync_search() -> list[dict[str, str]]:
        results: list[dict[str, str]] = []
        with DDGS() as ddgs:
            for query in _make_queries(person_name):
                try:
                    hits = ddgs.text(query, max_results=max_results_per_query)
                    for r in (hits or []):
                        results.append({
                            "url": r.get("href", ""),
                            "title": r.get("title", ""),
                            "snippet": r.get("body", ""),
                        })
                except Exception as e:
                    logger.debug(f"DDG query failed [{query}]: {e}")
        return results

    try:
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(_EXECUTOR, _sync_search)
        logger.info(f"DuckDuckGo returned {len(results)} raw results")
        return results
    except Exception as e:
        logger.error(f"DuckDuckGo search failed: {e}")
        return []


async def _search_wikipedia(
    person_name: str,
    client: httpx.AsyncClient,
) -> list[dict[str, str]]:
    """
    Uses the Wikipedia REST summary API (more reliable than HEAD requests)
    plus the MediaWiki action API for related article links.
    """
    results: list[dict[str, str]] = []
    slug = person_name.replace(" ", "_")

    try:
        # ── 1. REST summary endpoint ──────────────────────────────────────────
        summary_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote_plus(slug)}"
        resp = await client.get(summary_url, timeout=15, headers=_WIKI_HEADERS)
        if resp.status_code == 200:
            data = resp.json()
            canonical_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
            if not canonical_url:
                canonical_url = f"https://en.wikipedia.org/wiki/{quote_plus(slug)}"
            results.append({
                "url": canonical_url,
                "title": data.get("title", person_name) + " — Wikipedia",
                "snippet": (data.get("extract") or "")[:400],
            })
        else:
            logger.debug(f"Wikipedia REST summary returned {resp.status_code} for '{person_name}'")

        # ── 2. Internal links via MediaWiki API ───────────────────────────────
        links_url = (
            "https://en.wikipedia.org/w/api.php"
            f"?action=query&titles={quote_plus(person_name)}"
            "&prop=links&pllimit=100&plnamespace=0&format=json&origin=*"
        )
        resp = await client.get(links_url, timeout=15, headers=_WIKI_HEADERS)
        if resp.status_code == 200:
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                for link in page.get("links", []):
                    title = link.get("title", "")
                    if title:
                        link_url = (
                            "https://en.wikipedia.org/wiki/"
                            + quote_plus(title.replace(" ", "_"))
                        )
                        results.append({
                            "url": link_url,
                            "title": title + " — Wikipedia",
                            "snippet": f"Wikipedia article linked from {person_name} page",
                        })

        # ── 3. External links from Wikipedia page ─────────────────────────────
        ext_url = (
            "https://en.wikipedia.org/w/api.php"
            f"?action=query&titles={quote_plus(person_name)}"
            "&prop=extlinks&ellimit=100&format=json&origin=*"
        )
        resp = await client.get(ext_url, timeout=15, headers=_WIKI_HEADERS)
        if resp.status_code == 200:
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                for ext in page.get("extlinks", []):
                    ext_href = ext.get("*", "")
                    if ext_href and is_valid_url(ext_href):
                        results.append({
                            "url": ext_href,
                            "title": f"External link from {person_name} Wikipedia",
                            "snippet": person_name,
                        })

        logger.info(f"Wikipedia returned {len(results)} results")
    except Exception as e:
        logger.error(f"Wikipedia search failed: {e}")

    return results


async def _search_arxiv(person_name: str) -> list[dict[str, str]]:
    """
    Searches arXiv for papers by OR about the person.
    Uses both au: (author) and ti:/abs: (title/abstract) to catch both.
    """
    results: list[dict[str, str]] = []
    try:
        import arxiv

        # Two searches: authored by, and about (title/abstract)
        queries = [
            f'au:"{person_name}"',
            f'ti:"{person_name}"',
            f'abs:"{person_name}"',
        ]
        client = arxiv.Client()
        seen_ids: set[str] = set()

        for query in queries:
            search = arxiv.Search(
                query=query,
                max_results=15,
                sort_by=arxiv.SortCriterion.Relevance,
            )
            try:
                for paper in client.results(search):
                    if paper.entry_id not in seen_ids:
                        seen_ids.add(paper.entry_id)
                        results.append({
                            "url": paper.entry_id,
                            "title": paper.title,
                            "snippet": (paper.summary or "")[:300],
                        })
            except Exception as e:
                logger.debug(f"arXiv query '{query}' failed: {e}")

        logger.info(f"arXiv returned {len(results)} papers")
    except ImportError:
        logger.warning("arxiv not installed; skipping arXiv search")
    except Exception as e:
        logger.error(f"arXiv search failed: {e}")

    return results


async def _search_github(
    person_name: str,
    client: httpx.AsyncClient,
    token: str = "",
) -> list[dict[str, str]]:
    """
    Searches GitHub for users and substantive repositories.
    Student tribute pages are filtered out by _is_useful_github_repo().
    """
    results: list[dict[str, str]] = []
    headers: dict[str, str] = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        # Users
        resp = await client.get(
            f"https://api.github.com/search/users?q={quote_plus(person_name)}&per_page=5",
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            for user in resp.json().get("items", []):
                results.append({
                    "url": user["html_url"],
                    "title": f"GitHub profile: {user.get('login', '')}",
                    "snippet": user.get("bio") or "GitHub profile",
                })

        # Repositories — apply quality filter
        resp = await client.get(
            f"https://api.github.com/search/repositories"
            f"?q={quote_plus(person_name)}&sort=stars&per_page=20",
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            for repo in resp.json().get("items", []):
                if _is_useful_github_repo(repo):
                    results.append({
                        "url": repo["html_url"],
                        "title": repo.get("full_name", ""),
                        "snippet": repo.get("description") or "",
                    })

        logger.info(f"GitHub returned {len(results)} results (after quality filter)")
    except Exception as e:
        logger.error(f"GitHub search failed: {e}")

    return results


async def _search_youtube(
    person_name: str,
    youtube_api_key: str = "",
) -> list[dict[str, str]]:
    """
    Searches YouTube for interviews, talks, and documentaries.
    Uses YouTube Data API v3 if key is set; falls back to yt-dlp.
    """
    results: list[dict[str, str]] = []

    if youtube_api_key:
        try:
            queries = [
                f"{person_name} interview",
                f"{person_name} speech documentary",
                f"{person_name} biography film",
            ]
            async with httpx.AsyncClient() as yt_client:
                for query in queries:
                    resp = await yt_client.get(
                        "https://www.googleapis.com/youtube/v3/search",
                        params={
                            "q": query,
                            "part": "snippet",
                            "type": "video",
                            "maxResults": 10,
                            "key": youtube_api_key,
                        },
                        timeout=15,
                    )
                    if resp.status_code == 200:
                        for item in resp.json().get("items", []):
                            vid_id = item["id"].get("videoId", "")
                            if vid_id:
                                results.append({
                                    "url": f"https://www.youtube.com/watch?v={vid_id}",
                                    "title": item["snippet"]["title"],
                                    "snippet": item["snippet"].get("description", "")[:200],
                                })
            logger.info(f"YouTube API returned {len(results)} results")
            return results
        except Exception as e:
            logger.error(f"YouTube API search failed: {e}")

    # Fallback: yt-dlp flat search (runs sync in executor to avoid blocking)
    try:
        import yt_dlp

        def _ytdlp_search() -> list[dict[str, str]]:
            hits: list[dict[str, str]] = []
            ydl_opts = {
                "quiet": True,
                "no_warnings": True,
                "extract_flat": True,
            }
            queries = [
                f"{person_name} interview",
                f"{person_name} speech documentary",
            ]
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                for query in queries:
                    try:
                        info = ydl.extract_info(f"ytsearch5:{query}", download=False)
                        if info is None:
                            continue
                        for entry in (info.get("entries") or []):
                            if entry is None:
                                continue
                            vid_url = (
                                entry.get("webpage_url")
                                or entry.get("url")
                                or ""
                            )
                            if vid_url and "youtube.com" in vid_url:
                                hits.append({
                                    "url": vid_url,
                                    "title": entry.get("title", ""),
                                    "snippet": (entry.get("description") or "")[:200],
                                })
                    except Exception as e:
                        logger.debug(f"yt-dlp query failed [{query}]: {e}")
            return hits

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(_EXECUTOR, _ytdlp_search)
        logger.info(f"yt-dlp returned {len(results)} results")

    except ImportError:
        logger.warning("yt-dlp not installed; skipping YouTube fallback")
    except Exception as e:
        logger.error(f"yt-dlp search failed: {e}")

    return results


async def _search_wikiquote(
    person_name: str,
    client: httpx.AsyncClient,
) -> list[dict[str, str]]:
    """
    Wikiquote has extensive attributed quotes for notable people.
    Uses the public MediaWiki API — no key needed.
    """
    results: list[dict[str, str]] = []
    try:
        slug = person_name.replace(" ", "_")
        url = f"https://en.wikiquote.org/wiki/{quote_plus(slug)}"

        # Verify the page exists
        resp = await client.get(
            f"https://en.wikiquote.org/api/rest_v1/page/summary/{quote_plus(slug)}",
            timeout=10,
            headers=_WIKI_HEADERS,
        )
        if resp.status_code == 200:
            results.append({
                "url": url,
                "title": f"{person_name} — Wikiquote",
                "snippet": (resp.json().get("extract") or "")[:300],
            })
        logger.info(f"Wikiquote returned {len(results)} results")
    except Exception as e:
        logger.debug(f"Wikiquote search failed: {e}")

    return results


async def _search_internet_archive(
    person_name: str,
    client: httpx.AsyncClient,
) -> list[dict[str, str]]:
    """
    Internet Archive hosts historical speeches, books, and documents.
    Uses the public search API — no key needed.
    """
    results: list[dict[str, str]] = []
    try:
        resp = await client.get(
            "https://archive.org/advancedsearch.php",
            params={
                "q": f'subject:"{person_name}" OR creator:"{person_name}"',
                "fl[]": ["identifier", "title", "description", "mediatype"],
                "sort[]": "downloads desc",
                "rows": 20,
                "page": 1,
                "output": "json",
            },
            timeout=20,
        )
        if resp.status_code == 200:
            for doc in resp.json().get("response", {}).get("docs", []):
                identifier = doc.get("identifier", "")
                if identifier:
                    results.append({
                        "url": f"https://archive.org/details/{identifier}",
                        "title": doc.get("title", identifier),
                        "snippet": (doc.get("description") or "")[:200],
                    })
        logger.info(f"Internet Archive returned {len(results)} results")
    except Exception as e:
        logger.debug(f"Internet Archive search failed: {e}")

    return results


async def _search_serp(
    person_name: str,
    serp_api_key: str,
) -> list[dict[str, str]]:
    """SerpAPI Google Search — optional, requires SERP_API_KEY."""
    if not serp_api_key:
        return []

    results: list[dict[str, str]] = []
    try:
        from serpapi import GoogleSearch

        for query in _make_queries(person_name)[:10]:
            search = GoogleSearch({"q": query, "api_key": serp_api_key, "num": 10})
            for r in search.get_dict().get("organic_results", []):
                results.append({
                    "url": r.get("link", ""),
                    "title": r.get("title", ""),
                    "snippet": r.get("snippet", ""),
                })
            await asyncio.sleep(0.2)

        logger.info(f"SerpAPI returned {len(results)} results")
    except ImportError:
        logger.warning("google-search-results not installed; skipping SerpAPI")
    except Exception as e:
        logger.error(f"SerpAPI search failed: {e}")

    return results


# ── DiscoveryAgent ────────────────────────────────────────────────────────────

class DiscoveryAgent(BaseAgent):
    """
    Agent 1 / 10 — Discovers all publicly available URLs about a person.

    Pipeline state changes:
      IN  : state["person_name"]
      OUT : state["sources"]  (list[Source], sorted by trust_level desc)
    """

    agent_name = "discovery_agent"

    def __init__(self, rate_limiter: DomainRateLimiter | None = None) -> None:
        super().__init__(rate_limiter)
        self._settings = get_settings()

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        person_name: str = state["person_name"]

        self._logger.info(f"Discovering sources for: '{person_name}'")

        async with httpx.AsyncClient(
            follow_redirects=True,
            timeout=30,
            headers={"User-Agent": _WIKI_UA},
        ) as client:
            tasks = [
                _search_duckduckgo(person_name),
                _search_wikipedia(person_name, client),
                _search_arxiv(person_name),
                _search_github(person_name, client, token=self._settings.github_token),
                _search_youtube(person_name, youtube_api_key=self._settings.youtube_api_key),
                _search_wikiquote(person_name, client),
                _search_internet_archive(person_name, client),
                _search_serp(person_name, serp_api_key=self._settings.serp_api_key),
            ]

            backend_names = [
                "DuckDuckGo", "Wikipedia", "arXiv", "GitHub",
                "YouTube", "Wikiquote", "InternetArchive", "SerpAPI",
            ]
            raw_results: list[Any] = await asyncio.gather(*tasks, return_exceptions=True)

        # Flatten, isolate exceptions
        all_raw: list[dict[str, str]] = []
        for name, result in zip(backend_names, raw_results):
            if isinstance(result, Exception):
                self._logger.error(f"{name} backend raised: {result}")
                state.setdefault("errors", []).append(f"discovery/{name}: {result}")
            elif isinstance(result, list):
                self._logger.debug(f"{name}: {len(result)} raw results")
                all_raw.extend(result)

        # Build + deduplicate + sort
        sources = self._build_sources(all_raw, person_name)
        unique_sources = self._deduplicate(sources)
        unique_sources.sort(key=lambda s: (s.trust_level, s.relevance_score), reverse=True)
        unique_sources = unique_sources[: self._settings.max_sources]

        self._logger.success(
            f"Discovered {len(unique_sources)} unique sources for '{person_name}'"
        )

        state["sources"] = state.get("sources", []) + unique_sources
        state["stats"] = {**state.get("stats", {}), "sources_found": len(unique_sources)}
        return state

    # ── Internals ─────────────────────────────────────────────────────────────

    def _build_sources(
        self,
        raw: list[dict[str, str]],
        person_name: str,
    ) -> list[Source]:
        sources: list[Source] = []
        for item in raw:
            url = (item.get("url") or "").strip()
            if not url or not is_valid_url(url):
                continue

            source_type = classify_url(url)
            trust_level = int(TRUST_LEVEL_MAP.get(source_type, TrustLevel.LOWEST))
            title = item.get("title") or url
            snippet = item.get("snippet") or ""
            relevance = self._score_relevance(person_name, title, snippet)

            try:
                sources.append(Source(
                    url=url,
                    title=title,
                    source_type=source_type,
                    trust_level=trust_level,
                    person_name=person_name,
                    relevance_score=relevance,
                    metadata={"snippet": snippet[:500]},
                ))
            except Exception as e:
                self._logger.debug(f"Skipping invalid URL {url}: {e}")

        return sources

    @staticmethod
    def _deduplicate(sources: list[Source]) -> list[Source]:
        seen: set[str] = set()
        unique: list[Source] = []
        for src in sources:
            key = normalize_url(src.url)
            if key not in seen:
                seen.add(key)
                unique.append(src)
        return unique

    @staticmethod
    def _score_relevance(person_name: str, title: str, snippet: str) -> float:
        tokens = re.findall(r"\w+", person_name.lower())
        text = (title + " " + snippet).lower()
        if not tokens:
            return 0.0
        hits = sum(1 for t in tokens if t in text)
        return round(hits / len(tokens), 2)
