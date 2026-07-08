from typing import Any
import hashlib
import uuid

from pydantic import BaseModel, Field


def _make_chunk_id(doc_id: str, index: int) -> str:
    raw = f"{doc_id}:{index}"
    return "chunk_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


class Chunk(BaseModel):
    chunk_id: str = Field(default="")
    doc_id: str
    source_id: str
    url: str
    title: str
    person_name: str

    topic: str = Field(default="")
    text: str

    token_count: int = Field(default=0)
    char_count: int = Field(default=0)

    chunk_index: int = Field(default=0)
    total_chunks: int = Field(default=1)

    # Populated by embedding step (optional)
    embedding: list[float] | None = None

    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.chunk_id:
            self.chunk_id = _make_chunk_id(self.doc_id, self.chunk_index)
        if self.text and not self.char_count:
            self.char_count = len(self.text)
