from datetime import datetime, UTC
from enum import IntEnum
from typing import Any
import hashlib

from pydantic import BaseModel, Field, field_validator, computed_field


class SourceType(str):
    OFFICIAL_WEBSITE = "official_website"
    WIKIPEDIA = "wikipedia"
    BOOK = "book"
    RESEARCH_PAPER = "research_paper"
    PODCAST = "podcast"
    INTERVIEW = "interview"
    YOUTUBE = "youtube"
    CONFERENCE_TALK = "conference_talk"
    BLOG = "blog"
    NEWS_ARTICLE = "news_article"
    COMPANY_PAGE = "company_page"
    SOCIAL_MEDIA = "social_media"
    GOVERNMENT_RECORD = "government_record"
    PATENT = "patent"
    PUBLIC_SPEECH = "public_speech"
    GITHUB = "github"
    PDF_DOCUMENT = "pdf_document"
    UNKNOWN = "unknown"


class TrustLevel(IntEnum):
    LOWEST = 1
    LOW = 2
    MEDIUM = 3
    HIGH = 4
    HIGHEST = 5


# Maps source type strings → trust level
TRUST_LEVEL_MAP: dict[str, TrustLevel] = {
    SourceType.OFFICIAL_WEBSITE: TrustLevel.HIGHEST,
    SourceType.WIKIPEDIA: TrustLevel.HIGHEST,
    SourceType.RESEARCH_PAPER: TrustLevel.HIGHEST,
    SourceType.BOOK: TrustLevel.HIGHEST,
    SourceType.GOVERNMENT_RECORD: TrustLevel.HIGHEST,
    SourceType.PATENT: TrustLevel.HIGH,
    SourceType.NEWS_ARTICLE: TrustLevel.HIGH,
    SourceType.INTERVIEW: TrustLevel.HIGH,
    SourceType.CONFERENCE_TALK: TrustLevel.HIGH,
    SourceType.PDF_DOCUMENT: TrustLevel.HIGH,
    SourceType.YOUTUBE: TrustLevel.MEDIUM,
    SourceType.PODCAST: TrustLevel.MEDIUM,
    SourceType.SOCIAL_MEDIA: TrustLevel.MEDIUM,
    SourceType.GITHUB: TrustLevel.MEDIUM,
    SourceType.COMPANY_PAGE: TrustLevel.HIGH,
    SourceType.PUBLIC_SPEECH: TrustLevel.HIGH,
    SourceType.BLOG: TrustLevel.LOW,
    SourceType.UNKNOWN: TrustLevel.LOWEST,
}


def _make_source_id(url: str) -> str:
    return "src_" + hashlib.sha256(url.encode()).hexdigest()[:16]


class Source(BaseModel):
    source_id: str = Field(default="")
    url: str
    title: str = Field(default="Untitled")
    source_type: str = Field(default=SourceType.UNKNOWN)
    trust_level: int = Field(default=int(TrustLevel.LOWEST))
    person_name: str
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Populated by SourceRankingAgent
    trust_score: float = Field(default=0.0, ge=0.0, le=1.0)
    relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)

    # Populated by WebScrapingAgent
    scraped: bool = False
    scrape_error: str | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.source_id:
            self.source_id = _make_source_id(self.url)
        if self.trust_level == int(TrustLevel.LOWEST) and self.source_type != SourceType.UNKNOWN:
            self.trust_level = int(TRUST_LEVEL_MAP.get(self.source_type, TrustLevel.LOWEST))

    @field_validator("url")
    @classmethod
    def url_must_have_scheme(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError(f"URL must start with http:// or https://: {v}")
        return v.rstrip("/")
