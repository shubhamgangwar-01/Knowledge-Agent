"""
Unit tests for SourceRankingAgent.

Tests cover:
  - Individual scoring functions (deterministic, no network)
  - Full agent.execute() with a synthetic source list
  - Edge cases: empty input, unknown domain, URL penalties
"""

from __future__ import annotations

import pytest

from agents.source_ranking_agent import (
    SourceRankingAgent,
    _compute_final_score,
    _domain_trust_score,
    _primary_source_bonus,
    _relevance_score,
    _type_trust_score,
    _url_penalty,
    _priority_tier,
)
from models.source import Source, SourceType, TrustLevel


# ── Fixtures ──────────────────────────────────────────────────────────────────

PERSON = "Mahatma Gandhi"


def _src(
    url: str,
    source_type: str = SourceType.UNKNOWN,
    title: str = "",
    snippet: str = "",
) -> Source:
    return Source(
        url=url,
        title=title or url,
        source_type=source_type,
        person_name=PERSON,
        metadata={"snippet": snippet},
    )


def _state(sources: list[Source]) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-rank-001",
        "sources": sources,
        "errors": [],
        "stats": {},
    }


# ── Domain trust scoring ──────────────────────────────────────────────────────

class TestDomainTrustScore:
    def test_wikipedia_high_trust(self):
        score = _domain_trust_score("https://en.wikipedia.org/wiki/Mahatma_Gandhi")
        assert score >= 0.85

    def test_arxiv_high_trust(self):
        score = _domain_trust_score("https://arxiv.org/abs/2301.00001")
        assert score >= 0.90

    def test_archive_org_high_trust(self):
        score = _domain_trust_score("https://archive.org/details/someitem")
        assert score >= 0.88

    def test_news_site_medium_trust(self):
        score = _domain_trust_score("https://bbc.com/news/world-asia")
        assert 0.70 <= score <= 0.95

    def test_unknown_blog_low_trust(self):
        score = _domain_trust_score("https://somerandomblog.example.com/post")
        assert score <= 0.50

    def test_gov_tld_bonus(self):
        score_gov = _domain_trust_score("https://gandhiheritageportal.gov.in/resource")
        score_unknown = _domain_trust_score("https://gandhi-fake-site.example.com/resource")
        assert score_gov > score_unknown

    def test_edu_tld_bonus(self):
        score = _domain_trust_score("https://some.university.edu/gandhi")
        assert score > 0.40

    def test_www_stripped(self):
        # www. prefix should not affect score
        score_www = _domain_trust_score("https://www.bbc.com/article")
        score_bare = _domain_trust_score("https://bbc.com/article")
        assert abs(score_www - score_bare) < 0.05

    def test_subdomain_match(self):
        # en.wikipedia.org should match wikipedia.org entry
        score = _domain_trust_score("https://en.wikipedia.org/wiki/Foo")
        assert score >= 0.85


# ── Type trust scoring ────────────────────────────────────────────────────────

class TestTypeTrustScore:
    def test_government_record_highest(self):
        assert _type_trust_score(SourceType.GOVERNMENT_RECORD) >= 0.95

    def test_research_paper_very_high(self):
        assert _type_trust_score(SourceType.RESEARCH_PAPER) >= 0.90

    def test_wikipedia_high(self):
        assert _type_trust_score(SourceType.WIKIPEDIA) >= 0.85

    def test_blog_low(self):
        assert _type_trust_score(SourceType.BLOG) <= 0.40

    def test_social_media_low(self):
        assert _type_trust_score(SourceType.SOCIAL_MEDIA) <= 0.55

    def test_unknown_lowest(self):
        assert _type_trust_score(SourceType.UNKNOWN) <= 0.30

    def test_ordering(self):
        assert (
            _type_trust_score(SourceType.GOVERNMENT_RECORD)
            > _type_trust_score(SourceType.NEWS_ARTICLE)
            > _type_trust_score(SourceType.BLOG)
            > _type_trust_score(SourceType.UNKNOWN)
        )


# ── URL penalties ─────────────────────────────────────────────────────────────

class TestUrlPenalty:
    def test_no_penalty_clean_url(self):
        assert _url_penalty("https://en.wikipedia.org/wiki/Mahatma_Gandhi") == 0.0

    def test_special_page_penalty(self):
        penalty = _url_penalty("https://en.wikipedia.org/wiki/Special:Search")
        assert penalty < 0.0

    def test_category_page_penalty(self):
        penalty = _url_penalty("https://en.wikipedia.org/wiki/Category:Foo")
        assert penalty < 0.0

    def test_talk_page_heavy_penalty(self):
        penalty = _url_penalty("https://en.wikipedia.org/wiki/Talk:Gandhi")
        assert penalty <= -0.40

    def test_affiliate_penalty(self):
        penalty = _url_penalty("https://example.com/post?ref=affiliate123")
        assert penalty < 0.0

    def test_penalty_capped(self):
        # Even with multiple patterns, penalty should not go below -0.60
        penalty = _url_penalty(
            "https://en.wikipedia.org/wiki/Talk:Category:Special:affiliate?ref=promo"
        )
        assert penalty >= -0.60


# ── Relevance scoring ─────────────────────────────────────────────────────────

class TestRelevanceScore:
    def test_full_name_in_title_and_url(self):
        src = _src(
            url="https://en.wikipedia.org/wiki/Mahatma_Gandhi",
            title="Mahatma Gandhi — Wikipedia",
            snippet="Gandhi led the independence movement.",
        )
        score = _relevance_score(src, PERSON)
        assert score >= 0.80

    def test_no_name_zero_relevance(self):
        src = _src(
            url="https://example.com/random-article",
            title="How to Cook Pasta",
            snippet="Boil water and add salt.",
        )
        score = _relevance_score(src, PERSON)
        assert score == 0.0

    def test_partial_name_partial_relevance(self):
        src = _src(
            url="https://example.com/gandhi-memorial",
            title="Gandhi Memorial Site",
            snippet="A tribute to the freedom fighter.",
        )
        score_partial = _relevance_score(src, PERSON)
        src_full = _src(
            url="https://example.com/mahatma-gandhi",
            title="Mahatma Gandhi Biography",
            snippet="Mahatma Gandhi was born in 1869.",
        )
        score_full = _relevance_score(src_full, PERSON)
        assert score_full > score_partial

    def test_all_tokens_in_url(self):
        src = _src(url="https://example.com/mahatma-gandhi/biography")
        score = _relevance_score(src, PERSON)
        assert score > 0.0


# ── Primary source bonus ──────────────────────────────────────────────────────

class TestPrimarySourceBonus:
    def test_autobiography_high_bonus(self):
        src = _src(
            url="https://archive.org/details/MyExperiments",
            title="My Experiments with Truth — Autobiography of Gandhi",
            snippet="Gandhi's autobiography describing his spiritual journey.",
        )
        bonus = _primary_source_bonus(src, PERSON)
        assert bonus >= 0.20

    def test_collected_works_high_bonus(self):
        src = _src(
            url="https://archive.org/details/CollectedWorks",
            title="Collected Works of Mahatma Gandhi",
            snippet="Complete collected works.",
        )
        bonus = _primary_source_bonus(src, PERSON)
        assert bonus >= 0.40

    def test_government_record_bonus(self):
        src = _src(
            url="https://gandhiheritageportal.gov.in/record",
            source_type=SourceType.GOVERNMENT_RECORD,
            title="Government Record on Gandhi",
        )
        bonus = _primary_source_bonus(src, PERSON)
        assert bonus >= 0.40

    def test_random_blog_no_bonus(self):
        src = _src(
            url="https://randomsite.com/blog-about-gandhi",
            title="10 Facts About Gandhi",
            snippet="Gandhi was a great leader.",
        )
        bonus = _primary_source_bonus(src, PERSON)
        assert bonus <= 0.20

    def test_wikisource_high_bonus(self):
        src = _src(
            url="https://en.wikisource.org/wiki/Hind_Swaraj",
            title="Hind Swaraj — Wikisource",
        )
        bonus = _primary_source_bonus(src, PERSON)
        assert bonus >= 0.60


# ── Priority tier ─────────────────────────────────────────────────────────────

class TestPriorityTier:
    def test_first_item_tier_1(self):
        assert _priority_tier(0, 100) == 1

    def test_middle_item_tier_3(self):
        assert _priority_tier(40, 100) == 3

    def test_last_item_tier_4(self):
        assert _priority_tier(99, 100) == 4

    def test_tier_boundary_10pct(self):
        # rank 9 of 100 → tier 1 (9/100=0.09 < 0.10)
        assert _priority_tier(9, 100) == 1
        # rank 10 of 100 → tier 2 (10/100=0.10 >= 0.10)
        assert _priority_tier(10, 100) == 2


# ── Full agent execution ──────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestSourceRankingAgentExecute:

    async def test_sources_sorted_by_final_score(self):
        sources = [
            _src(
                "https://example.com/random",
                SourceType.BLOG,
                "Random Post",
                "Nothing about Gandhi",
            ),
            _src(
                "https://en.wikipedia.org/wiki/Mahatma_Gandhi",
                SourceType.WIKIPEDIA,
                "Mahatma Gandhi — Wikipedia",
                "Mahatma Gandhi was the leader of India's independence movement.",
            ),
            _src(
                "https://archive.org/details/gandhi-collected-works",
                SourceType.BOOK,
                "Collected Works of Mahatma Gandhi",
                "Complete collected works of Gandhi.",
            ),
        ]
        agent = SourceRankingAgent()
        result = await agent.execute(_state(sources))
        ranked = result["sources"]

        scores = [s.metadata["final_score"] for s in ranked]
        assert scores == sorted(scores, reverse=True), "Must be sorted descending by final_score"

    async def test_wikipedia_ranks_above_blog(self):
        sources = [
            _src("https://someblog.com/gandhi", SourceType.BLOG, "Gandhi facts", PERSON),
            _src(
                "https://en.wikipedia.org/wiki/Mahatma_Gandhi",
                SourceType.WIKIPEDIA,
                "Mahatma Gandhi",
                PERSON,
            ),
        ]
        agent = SourceRankingAgent()
        result = await agent.execute(_state(sources))
        ranked = result["sources"]

        urls = [s.url for s in ranked]
        wiki_pos = next(i for i, s in enumerate(ranked) if "wikipedia.org" in s.url)
        blog_pos = next(i for i, s in enumerate(ranked) if "someblog.com" in s.url)
        assert wiki_pos < blog_pos

    async def test_trust_and_relevance_scores_set(self):
        sources = [
            _src(
                "https://en.wikipedia.org/wiki/Mahatma_Gandhi",
                SourceType.WIKIPEDIA,
                "Mahatma Gandhi",
                PERSON,
            ),
        ]
        agent = SourceRankingAgent()
        result = await agent.execute(_state(sources))
        src = result["sources"][0]
        assert 0.0 < src.trust_score <= 1.0
        assert 0.0 <= src.relevance_score <= 1.0
        assert "final_score" in src.metadata
        assert "priority_tier" in src.metadata

    async def test_priority_tiers_assigned(self):
        sources = [
            _src(f"https://example{i}.com/page", SourceType.NEWS_ARTICLE, f"Article {i}", PERSON)
            for i in range(20)
        ]
        agent = SourceRankingAgent()
        result = await agent.execute(_state(sources))
        tiers = {s.metadata["priority_tier"] for s in result["sources"]}
        assert tiers <= {1, 2, 3, 4}

    async def test_empty_sources_no_crash(self):
        agent = SourceRankingAgent()
        result = await agent.execute(_state([]))
        assert result["sources"] == []

    async def test_url_penalty_applied(self):
        clean = _src(
            "https://en.wikipedia.org/wiki/Mahatma_Gandhi",
            SourceType.WIKIPEDIA,
            "Mahatma Gandhi",
            PERSON,
        )
        penalised = _src(
            "https://en.wikipedia.org/wiki/Talk:Mahatma_Gandhi",
            SourceType.WIKIPEDIA,
            "Talk: Mahatma Gandhi",
            PERSON,
        )
        agent = SourceRankingAgent()
        result = await agent.execute(_state([clean, penalised]))
        ranked = result["sources"]

        clean_score = next(s.metadata["final_score"] for s in ranked if "Talk:" not in s.url)
        penalised_score = next(s.metadata["final_score"] for s in ranked if "Talk:" in s.url)
        assert clean_score > penalised_score

    async def test_stats_updated(self):
        sources = [
            _src("https://en.wikipedia.org/wiki/Mahatma_Gandhi", SourceType.WIKIPEDIA, "Wiki", PERSON)
        ]
        agent = SourceRankingAgent()
        result = await agent.execute(_state(sources))
        stats = result["stats"]
        assert "sources_ranked" in stats
        assert "tier_breakdown" in stats
        assert stats["sources_ranked"] == 1
