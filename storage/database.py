"""
Async SQLite database via SQLAlchemy 2.0 (aiosqlite driver).

Stores metadata for every pipeline artifact so agents can query
what has already been processed without re-reading large JSON files.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    JSON,
    String,
    Text,
    select,
    update,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from utils.logger import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    pass


# ── ORM tables ────────────────────────────────────────────────────────────────

class SourceRow(Base):
    __tablename__ = "sources"

    source_id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False, index=True)
    person_name = Column(String(256), nullable=False, index=True)
    url = Column(Text, nullable=False)
    title = Column(Text, nullable=True)
    source_type = Column(String(64), nullable=False)
    trust_level = Column(Integer, nullable=False, default=1)
    trust_score = Column(Float, nullable=False, default=0.0)
    relevance_score = Column(Float, nullable=False, default=0.0)
    scraped = Column(Boolean, nullable=False, default=False)
    scrape_error = Column(Text, nullable=True)
    discovered_at = Column(DateTime, nullable=False, default=datetime.utcnow)
    extra = Column(JSON, nullable=True)


class DocumentRow(Base):
    __tablename__ = "documents"

    doc_id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False, index=True)
    source_id = Column(String(64), nullable=False, index=True)
    person_name = Column(String(256), nullable=False)
    url = Column(Text, nullable=False)
    title = Column(Text, nullable=True)
    word_count = Column(Integer, nullable=False, default=0)
    scraped_at = Column(DateTime, nullable=False, default=datetime.utcnow)


class ChunkRow(Base):
    __tablename__ = "chunks"

    chunk_id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False, index=True)
    doc_id = Column(String(64), nullable=False, index=True)
    source_id = Column(String(64), nullable=False)
    person_name = Column(String(256), nullable=False)
    topic = Column(String(256), nullable=True)
    token_count = Column(Integer, nullable=False, default=0)
    chunk_index = Column(Integer, nullable=False, default=0)


class QAPairRow(Base):
    __tablename__ = "qa_pairs"

    qa_id = Column(String(64), primary_key=True)
    run_id = Column(String(64), nullable=False, index=True)
    person_name = Column(String(256), nullable=False)
    chunk_id = Column(String(64), nullable=False, index=True)
    reasoning_type = Column(String(64), nullable=True)
    category = Column(String(64), nullable=True)
    difficulty = Column(String(16), nullable=True)
    confidence = Column(Float, nullable=False, default=0.0)
    verified = Column(Boolean, nullable=False, default=False)
    generated_at = Column(DateTime, nullable=False, default=datetime.utcnow)


# ── Database client ───────────────────────────────────────────────────────────

class Database:
    def __init__(self, db_path: Path) -> None:
        self._url = f"sqlite+aiosqlite:///{db_path}"
        self._engine = create_async_engine(self._url, echo=False)
        self._session_factory = async_sessionmaker(
            self._engine, expire_on_commit=False, class_=AsyncSession
        )

    async def init(self) -> None:
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info(f"Database initialised at {self._url}")

    async def close(self) -> None:
        await self._engine.dispose()

    def session(self) -> AsyncSession:
        return self._session_factory()

    # ── Sources ───────────────────────────────────────────────────────────────

    async def upsert_source(self, run_id: str, source: Any) -> None:
        async with self.session() as sess:
            row = SourceRow(
                source_id=source.source_id,
                run_id=run_id,
                person_name=source.person_name,
                url=source.url,
                title=source.title,
                source_type=source.source_type,
                trust_level=source.trust_level,
                trust_score=source.trust_score,
                relevance_score=source.relevance_score,
                scraped=source.scraped,
                scrape_error=source.scrape_error,
                discovered_at=source.discovered_at,
                extra=source.metadata,
            )
            await sess.merge(row)
            await sess.commit()

    async def mark_scraped(self, source_id: str, error: str | None = None) -> None:
        async with self.session() as sess:
            await sess.execute(
                update(SourceRow)
                .where(SourceRow.source_id == source_id)
                .values(scraped=True, scrape_error=error)
            )
            await sess.commit()

    async def get_unscraped_sources(self, run_id: str) -> list[SourceRow]:
        async with self.session() as sess:
            result = await sess.execute(
                select(SourceRow).where(
                    SourceRow.run_id == run_id,
                    SourceRow.scraped == False,
                    SourceRow.scrape_error == None,
                )
            )
            return list(result.scalars().all())

    # ── Stats ─────────────────────────────────────────────────────────────────

    async def count_table(self, table: type, run_id: str) -> int:
        async with self.session() as sess:
            result = await sess.execute(
                select(table).where(table.run_id == run_id)
            )
            return len(result.scalars().all())
