"""
LangGraph pipeline orchestrator.

Current status:
  ✅ Stage 1  — DiscoveryAgent
  ✅ Stage 2  — SourceRankingAgent
  ✅ Stage 3  — WebScrapingAgent
  ✅ Stage 4  — VideoAgent
  ✅ Stage 5  — PDFAgent
  ✅ Stage 6  — CleaningAgent
  ✅ Stage 7  — SemanticChunkingAgent
  ✅ Stage 8  — KnowledgeExtractionAgent
  ✅ Stage 9  — QAGenerationAgent
  ✅ Stage 10 — VerificationAgent

New agents are registered by adding them to `_build_graph()`.
"""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.graph import END, START, StateGraph

from agents.discovery_agent import DiscoveryAgent
from agents.source_ranking_agent import SourceRankingAgent
from agents.web_scraping_agent import WebScrapingAgent
from agents.video_agent import VideoAgent
from agents.pdf_agent import PDFAgent
from agents.cleaning_agent import CleaningAgent
from agents.chunking_agent import SemanticChunkingAgent
from agents.knowledge_agent import KnowledgeExtractionAgent
from agents.qa_agent import QAGenerationAgent
from agents.verification_agent import VerificationAgent
from config.settings import get_settings
from core.state import make_initial_state
from storage.database import Database
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)
settings = get_settings()


class Pipeline:
    """
    Assembles all agents into a LangGraph StateGraph and runs them in order.
    Call `run(person_name)` to execute the full pipeline.
    """

    def __init__(self, max_documents: int = 200) -> None:
        self._rate_limiter = DomainRateLimiter(default_rate=settings.requests_per_second)
        self._db = Database(settings.db_path)
        self._storage = FileStorage(settings.data_dir)
        self._max_documents = max_documents
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        graph = StateGraph(dict)

        # ── Stage 1: Discovery ────────────────────────────────────────────────
        discovery = DiscoveryAgent(rate_limiter=self._rate_limiter)
        graph.add_node("discovery", discovery.run)

        # ── Stage 2: Source Ranking ───────────────────────────────────────────
        ranking = SourceRankingAgent(rate_limiter=self._rate_limiter)
        graph.add_node("ranking", ranking.run)

        # ── Stage 3: Web Scraping ─────────────────────────────────────────────
        scraping = WebScrapingAgent(
            rate_limiter=self._rate_limiter,
            max_documents=self._max_documents,
        )
        graph.add_node("scraping", scraping.run)

        # ── Stage 4: Video (YouTube captions / Whisper transcription) ─────────
        video = VideoAgent(
            rate_limiter=self._rate_limiter,
            max_videos=self._max_documents,
        )
        graph.add_node("video", video.run)

        # ── Stage 5: PDF (direct PDFs + archive.org books) ───────────────────
        pdf = PDFAgent(
            rate_limiter=self._rate_limiter,
            max_pdfs=self._max_documents,
        )
        graph.add_node("pdf", pdf.run)

        # ── Stage 6: Cleaning (deduplicate + boilerplate removal) ─────────────
        cleaning = CleaningAgent(rate_limiter=self._rate_limiter)
        graph.add_node("cleaning", cleaning.run)

        # ── Stage 7: Semantic Chunking ────────────────────────────────────────
        chunking = SemanticChunkingAgent(rate_limiter=self._rate_limiter)
        graph.add_node("chunking", chunking.run)

        # ── Stage 8: Knowledge Extraction (LLM-based) ────────────────────────
        knowledge = KnowledgeExtractionAgent(rate_limiter=self._rate_limiter)
        graph.add_node("knowledge", knowledge.run)

        # ── Stage 9: QA Generation (LLM-based, first-person SFT pairs) ────────
        qa_gen = QAGenerationAgent(rate_limiter=self._rate_limiter)
        graph.add_node("qa_gen", qa_gen.run)

        # ── Stage 10: Verification (deterministic quality gate) ───────────────
        verification = VerificationAgent(rate_limiter=self._rate_limiter)
        graph.add_node("verification", verification.run)

        # ── Edges ─────────────────────────────────────────────────────────────
        graph.add_edge(START, "discovery")
        graph.add_edge("discovery", "ranking")
        graph.add_edge("ranking", "scraping")
        graph.add_edge("scraping", "video")
        graph.add_edge("video", "pdf")
        graph.add_edge("pdf", "cleaning")
        graph.add_edge("cleaning", "chunking")
        graph.add_edge("chunking", "knowledge")
        graph.add_edge("knowledge", "qa_gen")
        graph.add_edge("qa_gen", "verification")
        graph.add_edge("verification", END)

        return graph.compile()

    async def run(self, person_name: str) -> dict[str, Any]:
        run_id = str(uuid.uuid4())[:8]
        person_slug = slugify(person_name)

        settings.ensure_dirs()
        await self._db.init()

        logger.info(f"Pipeline run_id={run_id} target='{person_name}'")

        initial_state = make_initial_state(person_name=person_name, run_id=run_id)
        final_state: dict[str, Any] = await self._graph.ainvoke(initial_state)

        # ── Persist ───────────────────────────────────────────────────────────
        sources = final_state.get("sources", [])
        if sources:
            await self._storage.save_sources(person_slug, sources)
            for src in sources:
                await self._db.upsert_source(run_id, src)

        documents = final_state.get("documents", [])
        if documents:
            await self._storage.save_documents(person_slug, documents)

        stats = {
            **final_state.get("stats", {}),
            "run_id": run_id,
            "person_name": person_name,
            "errors": final_state.get("errors", []),
        }
        await self._storage.save_statistics(person_slug, stats)

        logger.success(f"Pipeline complete. Stats: {stats}")
        await self._db.close()

        return final_state
