"""
Standalone runner for the Web Scraping Agent.
Loads already-ranked sources (run_ranking.py first), scrapes them,
and saves documents to data/cleaned/.

Usage:
    python scripts/run_scraping.py "Mahatma Gandhi"
    python scripts/run_scraping.py "Elon Musk" --max-docs 50 --tier 1
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.web_scraping_agent import WebScrapingAgent
from config.settings import get_settings
from models.source import Source
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import setup_logging


async def run(person_name: str, max_docs: int, tier_cap: int) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging(log_level=settings.log_level, log_dir=settings.logs_dir)

    person_slug = slugify(person_name)
    storage = FileStorage(settings.data_dir)

    raw = await storage.load_sources(person_slug)
    if not raw:
        print(f"No ranked sources for '{person_name}'. Run run_ranking.py first.")
        return

    sources = [Source(**s) for s in raw]

    # Optionally cap by priority tier
    if tier_cap < 4:
        sources = [s for s in sources if s.metadata.get("priority_tier", 4) <= tier_cap]
        print(f"Filtered to {len(sources)} sources at tier ≤ {tier_cap}")

    state = {
        "person_name": person_name,
        "run_id": "scraping-test",
        "sources": sources,
        "documents": [],
        "errors": [],
        "stats": {},
    }

    agent = WebScrapingAgent(max_documents=max_docs)
    result = await agent.run(state)

    documents = result["documents"]
    stats = result.get("stats", {})
    errors = [s for s in sources if s.scrape_error]

    print(f"\n{'='*65}")
    print(f"  Scraping complete for: {person_name}")
    print(f"  Documents scraped    : {stats.get('documents_scraped', 0)}")
    print(f"  Scrape errors        : {stats.get('scrape_errors', 0)}")
    print(f"  Total word count     : {sum(d.word_count for d in documents):,}")
    print(f"  Saved to             : data/cleaned/")
    print(f"{'='*65}\n")

    if documents:
        print("Sample documents (first 5):")
        for doc in documents[:5]:
            tier = doc.metadata.get("priority_tier", "?")
            print(f"  T{tier}  {doc.word_count:>6} words  {doc.title[:60]}")
            print(f"         {doc.url[:70]}")

    if errors:
        print(f"\nTop scrape errors ({min(5, len(errors))}):")
        for src in errors[:5]:
            print(f"  [{src.source_type}] {src.url[:60]}")
            print(f"    → {src.scrape_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Web Scraping Agent standalone")
    parser.add_argument("person_name", help='e.g. "Mahatma Gandhi"')
    parser.add_argument("--max-docs", type=int, default=50,
                        help="Max documents to scrape (default 50 for test runs)")
    parser.add_argument("--tier", type=int, default=4, choices=[1, 2, 3, 4],
                        help="Only scrape sources at this tier or better (1=highest)")
    args = parser.parse_args()
    asyncio.run(run(args.person_name, args.max_docs, args.tier))


if __name__ == "__main__":
    main()
