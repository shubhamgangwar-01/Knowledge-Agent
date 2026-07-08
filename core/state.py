"""
LangGraph pipeline state.

Every field that accumulates results uses `Annotated[list, operator.add]`
so parallel branches can safely merge their outputs.
"""

import operator
from typing import Annotated, Any

from models.chunk import Chunk
from models.document import Document
from models.knowledge import KnowledgeItem
from models.qa_pair import QAPair
from models.source import Source


class PipelineState(dict):
    """
    Typed dict used as the LangGraph state.
    All list fields are additive (Annotated with operator.add) so parallel
    agent nodes merge correctly without overwriting each other.
    """

    # ── Inputs ────────────────────────────────────────────────────────────────
    person_name: str
    run_id: str

    # ── Agent outputs (accumulate across nodes) ───────────────────────────────
    sources: Annotated[list[Source], operator.add]
    documents: Annotated[list[Document], operator.add]
    chunks: Annotated[list[Chunk], operator.add]
    knowledge_items: Annotated[list[KnowledgeItem], operator.add]
    qa_pairs: Annotated[list[QAPair], operator.add]
    verified_qa_pairs: Annotated[list[QAPair], operator.add]

    # ── Diagnostics ───────────────────────────────────────────────────────────
    errors: Annotated[list[str], operator.add]
    stats: dict[str, Any]


def make_initial_state(person_name: str, run_id: str) -> dict[str, Any]:
    """Factory for a fresh pipeline state."""
    return {
        "person_name": person_name,
        "run_id": run_id,
        "sources": [],
        "documents": [],
        "chunks": [],
        "knowledge_items": [],
        "qa_pairs": [],
        "verified_qa_pairs": [],
        "errors": [],
        "stats": {
            "sources_found": 0,
            "documents_scraped": 0,
            "chunks_created": 0,
            "knowledge_items_extracted": 0,
            "qa_pairs_generated": 0,
            "qa_pairs_verified": 0,
        },
    }
