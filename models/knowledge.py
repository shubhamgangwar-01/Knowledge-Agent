from datetime import datetime, UTC
from typing import Any
import hashlib

from pydantic import BaseModel, Field


class KnowledgeCategory(str):
    FACT = "fact"
    TIMELINE = "timeline"
    ACHIEVEMENT = "achievement"
    QUOTE = "quote"
    PROJECT = "project"
    ORGANIZATION = "organization"
    RELATIONSHIP = "relationship"
    AWARD = "award"
    EDUCATION = "education"
    COMPANY = "company"
    BOOK = "book"
    TECHNOLOGY = "technology"
    OPINION = "opinion"
    PERSONALITY = "personality"


def _make_item_id(chunk_id: str, content: str) -> str:
    raw = f"{chunk_id}:{content[:64]}"
    return "ki_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


class KnowledgeItem(BaseModel):
    item_id: str = Field(default="")
    chunk_id: str
    source_id: str
    url: str
    person_name: str

    category: str
    subject: str = Field(description="The entity this knowledge is about")
    content: str = Field(description="The extracted fact / quote / event in plain text")

    entities: list[str] = Field(default_factory=list)
    date: str | None = Field(default=None, description="ISO date string if temporal")

    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extracted_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.item_id:
            self.item_id = _make_item_id(self.chunk_id, self.content)
