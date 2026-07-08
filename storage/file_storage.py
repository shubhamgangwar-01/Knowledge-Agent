"""
File-based storage for all pipeline artefacts.

Each stage writes/reads from:
  data/raw/          — raw scraped text (one JSON per document)
  data/cleaned/      — cleaned text
  data/chunks/       — semantic chunks
  data/extracted/    — knowledge items
  data/datasets/     — final QA pairs

All writes are async (aiofiles) and use orjson for performance.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import aiofiles
import orjson

from utils.helpers import slugify
from utils.logger import get_logger

logger = get_logger(__name__)


class FileStorage:
    def __init__(self, data_dir: Path) -> None:
        self._data_dir = data_dir
        self._raw = data_dir / "raw"
        self._cleaned = data_dir / "cleaned"
        self._chunks = data_dir / "chunks"
        self._extracted = data_dir / "extracted"
        self._datasets = data_dir / "datasets"

        for d in [self._raw, self._cleaned, self._chunks, self._extracted, self._datasets]:
            d.mkdir(parents=True, exist_ok=True)

    # ── Low-level helpers ─────────────────────────────────────────────────────

    async def _write_json(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        async with aiofiles.open(path, "wb") as f:
            await f.write(
                orjson.dumps(data, option=orjson.OPT_INDENT_2 | orjson.OPT_NON_STR_KEYS)
            )

    async def _read_json(self, path: Path) -> Any:
        async with aiofiles.open(path, "rb") as f:
            return orjson.loads(await f.read())

    # ── Raw sources index ─────────────────────────────────────────────────────

    async def save_sources(self, person_slug: str, sources: list[Any]) -> Path:
        path = self._raw / f"{person_slug}_raw_sources.json"
        payload = [s.model_dump(mode="json") for s in sources]
        await self._write_json(path, payload)
        logger.info(f"Saved {len(sources)} sources → {path}")
        return path

    async def load_sources(self, person_slug: str) -> list[dict]:
        path = self._raw / f"{person_slug}_raw_sources.json"
        if not path.exists():
            return []
        return await self._read_json(path)

    # ── Documents ─────────────────────────────────────────────────────────────

    async def save_document(self, person_slug: str, doc: Any) -> Path:
        path = self._raw / person_slug / f"{doc.doc_id}.json"
        await self._write_json(path, doc.model_dump(mode="json"))
        return path

    async def save_documents(self, person_slug: str, docs: list[Any]) -> Path:
        path = self._cleaned / f"{person_slug}_documents.json"
        payload = [d.model_dump(mode="json") for d in docs]
        await self._write_json(path, payload)
        logger.info(f"Saved {len(docs)} documents → {path}")
        return path

    async def load_documents(self, person_slug: str) -> list[dict]:
        path = self._cleaned / f"{person_slug}_documents.json"
        if not path.exists():
            return []
        return await self._read_json(path)

    async def save_cleaned_documents(self, person_slug: str, docs: list[Any]) -> Path:
        path = self._cleaned / f"{person_slug}_cleaned_documents.json"
        payload = [d.model_dump(mode="json") for d in docs]
        await self._write_json(path, payload)
        logger.info(f"Saved {len(docs)} cleaned documents → {path}")
        return path

    # ── Chunks ────────────────────────────────────────────────────────────────

    async def save_chunks(self, person_slug: str, chunks: list[Any]) -> Path:
        path = self._chunks / f"{person_slug}_chunks.json"
        payload = [c.model_dump(mode="json") for c in chunks]
        await self._write_json(path, payload)
        logger.info(f"Saved {len(chunks)} chunks → {path}")
        return path

    # ── Knowledge ─────────────────────────────────────────────────────────────

    async def save_knowledge(self, person_slug: str, items: list[Any]) -> Path:
        path = self._extracted / f"{person_slug}_knowledge.json"
        payload = [i.model_dump(mode="json") for i in items]
        await self._write_json(path, payload)
        logger.info(f"Saved {len(items)} knowledge items → {path}")
        return path

    # ── QA Dataset ────────────────────────────────────────────────────────────

    async def save_qa_dataset(self, person_slug: str, pairs: list[Any]) -> Path:
        path = self._datasets / f"{person_slug}_qa_dataset.json"
        payload = [p.to_full_record() for p in pairs]
        await self._write_json(path, payload)
        logger.info(f"Saved {len(pairs)} QA pairs → {path}")
        return path

    async def save_sft_dataset(self, person_slug: str, pairs: list[Any]) -> Path:
        """Saves the minimal SFT format (messages: [system, user, assistant])."""
        path = self._datasets / f"{person_slug}_sft_dataset.jsonl"
        async with aiofiles.open(path, "wb") as f:
            for pair in pairs:
                line = orjson.dumps(pair.to_sft_record()) + b"\n"
                await f.write(line)
        logger.info(f"Saved {len(pairs)} SFT records → {path}")
        return path

    # ── Statistics ────────────────────────────────────────────────────────────

    async def save_statistics(self, person_slug: str, stats: dict) -> Path:
        path = self._datasets / f"{person_slug}_statistics.json"
        await self._write_json(path, stats)
        return path
