from datetime import datetime, UTC
from typing import Any
import hashlib

from pydantic import BaseModel, Field


def _make_doc_id(url: str) -> str:
    return "doc_" + hashlib.sha256(url.encode()).hexdigest()[:16]


class Document(BaseModel):
    doc_id: str = Field(default="")
    source_id: str
    url: str
    title: str = Field(default="Untitled")
    person_name: str

    raw_content: str = Field(default="")
    cleaned_content: str | None = None

    word_count: int = Field(default=0)
    char_count: int = Field(default=0)
    language: str = Field(default="en")

    scraped_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.doc_id:
            self.doc_id = _make_doc_id(self.url)
        if self.raw_content and not self.word_count:
            self.word_count = len(self.raw_content.split())
            self.char_count = len(self.raw_content)
