"""
Standalone runner for the Cleaning Agent.
Loads documents already scraped by Agents 3-5, cleans and deduplicates them,
and saves the result to data/cleaned/{slug}_cleaned_documents.json.

Usage:
    python scripts/run_cleaning.py "Mahatma Gandhi"
    python scripts/run_cleaning.py "Elon Musk" --near-dupe-threshold 0.9
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.cleaning_agent import CleaningAgent
from config.settings import get_settings
from models.document import Document
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import setup_logging


async def run(person_name: str, near_dupe_threshold: float, min_words: int) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging(log_level=settings.log_level, log_dir=settings.logs_dir)

    person_slug = slugify(person_name)
    storage = FileStorage(settings.data_dir)

    raw = await storage.load_documents(person_slug)
    if not raw:
        print(f"No documents for '{person_name}'. Run run_scraping.py / run_pdf.py first.")
        return

    docs = [Document(**d) for d in raw]
    print(f"Loaded {len(docs)} documents. Cleaning...")

    state = {
        "person_name": person_name,
        "run_id": "cleaning-test",
        "sources": [],
        "documents": docs,
        "errors": [],
        "stats": {},
    }

    agent = CleaningAgent(near_dupe_threshold=near_dupe_threshold, min_words=min_words)
    result = await agent.run(state)

    survivors = result["documents"]
    stats = result.get("stats", {})

    print(f"\n{'='*65}")
    print(f"  Cleaning complete for: {person_name}")
    print(f"  Documents in         : {stats.get('docs_before_cleaning', len(docs))}")
    print(f"  Quality removed      : {stats.get('quality_removed', 0)}")
    print(f"  Exact dupes removed  : {stats.get('exact_dupes_removed', 0)}")
    print(f"  Near-dupes removed   : {stats.get('near_dupes_removed', 0)}")
    print(f"  Documents out        : {stats.get('docs_after_cleaning', len(survivors))}")
    print(f"  Total words          : {stats.get('total_words_cleaned', 0):,}")
    print(f"  Saved to             : data/cleaned/")
    print(f"{'='*65}\n")

    if survivors:
        print("Top documents by word count (first 10):")
        for doc in sorted(survivors, key=lambda d: d.word_count, reverse=True)[:10]:
            print(f"  {doc.word_count:>6} words  {doc.title[:55]}")
            print(f"           {doc.url[:68]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cleaning Agent standalone")
    parser.add_argument("person_name", help='e.g. "Mahatma Gandhi"')
    parser.add_argument(
        "--near-dupe-threshold", type=float, default=0.85,
        help="Jaccard similarity threshold for near-duplicate removal (default 0.85)",
    )
    parser.add_argument(
        "--min-words", type=int, default=100,
        help="Minimum words per document after cleaning (default 100)",
    )
    args = parser.parse_args()
    asyncio.run(run(args.person_name, args.near_dupe_threshold, args.min_words))


if __name__ == "__main__":
    main()
