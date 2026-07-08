"""
Standalone runner for the Semantic Chunking Agent.
Loads cleaned documents (run_cleaning.py first), chunks them, and saves
the result to data/chunks/{slug}_chunks.json.

Usage:
    python scripts/run_chunking.py "Mahatma Gandhi"
    python scripts/run_chunking.py "Elon Musk" --target-words 300 --max-words 500
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.chunking_agent import SemanticChunkingAgent
from config.settings import get_settings
from models.document import Document
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import setup_logging


async def run(person_name: str, target_words: int, max_words: int, overlap_words: int) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging(log_level=settings.log_level, log_dir=settings.logs_dir)

    person_slug = slugify(person_name)
    storage = FileStorage(settings.data_dir)

    # Prefer cleaned documents; fall back to raw scraped documents
    raw = await storage.load_documents(person_slug)
    if not raw:
        print(f"No documents for '{person_name}'. Run run_scraping.py / run_cleaning.py first.")
        return

    docs = [Document(**d) for d in raw]
    print(f"Loaded {len(docs)} documents. Chunking (target={target_words} words)...")

    state = {
        "person_name": person_name,
        "run_id": "chunking-test",
        "sources": [],
        "documents": docs,
        "chunks": [],
        "errors": [],
        "stats": {},
    }

    agent = SemanticChunkingAgent(
        target_words=target_words,
        max_words=max_words,
        overlap_words=overlap_words,
    )
    result = await agent.run(state)

    chunks = result["chunks"]
    stats = result.get("stats", {})

    print(f"\n{'='*65}")
    print(f"  Chunking complete for: {person_name}")
    print(f"  Documents processed  : {len(docs)}")
    print(f"  Chunks created       : {stats.get('chunks_created', len(chunks))}")
    print(f"  Total chunk words    : {stats.get('total_chunk_words', 0):,}")
    print(f"  Avg words / chunk    : {stats.get('avg_chunk_words', 0)}")
    print(f"  Saved to             : data/chunks/")
    print(f"{'='*65}\n")

    if chunks:
        print("Sample chunks (first 5):")
        for chunk in chunks[:5]:
            print(f"  [{chunk.chunk_index+1}/{chunk.total_chunks}] {len(chunk.text.split()):>4} words")
            print(f"  Topic : {chunk.topic[:70]}")
            print(f"  Source: {chunk.url[:65]}")
            print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Semantic Chunking Agent standalone")
    parser.add_argument("person_name", help='e.g. "Mahatma Gandhi"')
    parser.add_argument("--target-words", type=int, default=400,
                        help="Target words per chunk (default 400)")
    parser.add_argument("--max-words", type=int, default=600,
                        help="Hard max words per chunk (default 600)")
    parser.add_argument("--overlap-words", type=int, default=50,
                        help="Overlap words between chunks (default 50)")
    args = parser.parse_args()
    asyncio.run(run(args.person_name, args.target_words, args.max_words, args.overlap_words))


if __name__ == "__main__":
    main()
