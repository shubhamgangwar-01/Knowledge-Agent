"""
QA pair model designed for persona fine-tuning (SFT).

The answer_style field controls how the fine-tuned model will respond:
  - first_person : "I founded SpaceX because..."  (for persona immersion)
  - third_person : "Elon Musk founded SpaceX..."  (for factual retrieval)
  - factual      : Direct fact without framing     (for evaluation benchmarks)
"""

from datetime import datetime, UTC
from typing import Any
import hashlib

from pydantic import BaseModel, Field


class AnswerStyle(str):
    FIRST_PERSON = "first_person"
    THIRD_PERSON = "third_person"
    FACTUAL = "factual"


class ReasoningType(str):
    FACTUAL = "factual"
    TIMELINE = "timeline"
    CAUSAL = "causal"
    COMPARATIVE = "comparative"
    MULTI_HOP = "multi_hop"
    OPINION = "opinion"
    BIOGRAPHICAL = "biographical"
    TECHNICAL = "technical"
    MOTIVATIONAL = "motivational"
    RELATIONAL = "relational"


class Difficulty(str):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class SourceReference(BaseModel):
    url: str
    title: str
    paragraph: str = Field(description="Exact paragraph from source that supports the answer")
    chunk_id: str


def _make_qa_id(question: str, person_name: str) -> str:
    raw = f"{person_name}:{question[:128]}"
    return "qa_" + hashlib.sha256(raw.encode()).hexdigest()[:16]


class QAPair(BaseModel):
    """
    One fine-tuning record. Maps to the SFT format:
      system  → instruction
      user    → question
      assistant → answer
    """

    qa_id: str = Field(default="")
    person_name: str

    # SFT fields
    instruction: str = Field(
        description="System prompt that sets the persona for fine-tuning"
    )
    question: str
    answer: str

    # Quality metadata
    answer_style: str = Field(default=AnswerStyle.FIRST_PERSON)
    reasoning_type: str = Field(default=ReasoningType.FACTUAL)
    category: str = Field(default="general")
    difficulty: str = Field(default=Difficulty.MEDIUM)
    topic: str = Field(default="")
    entities: list[str] = Field(default_factory=list)

    # Traceability (required for every pair)
    source_documents: list[SourceReference] = Field(default_factory=list)
    evidence: list[str] = Field(
        description="Exact sentences from sources that directly support the answer",
        default_factory=list,
    )

    # Verification
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    verified: bool = Field(default=False)

    # Provenance
    chunk_id: str = Field(default="")
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    def model_post_init(self, __context: Any) -> None:
        if not self.qa_id:
            self.qa_id = _make_qa_id(self.question, self.person_name)

    def to_sft_record(self) -> dict[str, Any]:
        """Returns the minimal SFT format for fine-tuning frameworks."""
        return {
            "messages": [
                {"role": "system", "content": self.instruction},
                {"role": "user", "content": self.question},
                {"role": "assistant", "content": self.answer},
            ]
        }

    def to_full_record(self) -> dict[str, Any]:
        """Returns the full record with all traceability metadata."""
        return {
            "qa_id": self.qa_id,
            "instruction": self.instruction,
            "question": self.question,
            "answer": self.answer,
            "answer_style": self.answer_style,
            "reasoning_type": self.reasoning_type,
            "category": self.category,
            "difficulty": self.difficulty,
            "topic": self.topic,
            "entities": self.entities,
            "source_documents": [s.model_dump() for s in self.source_documents],
            "evidence": self.evidence,
            "confidence": self.confidence,
            "verified": self.verified,
            "chunk_id": self.chunk_id,
            "person_name": self.person_name,
            "generated_at": self.generated_at.isoformat(),
        }
