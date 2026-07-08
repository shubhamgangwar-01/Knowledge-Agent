"""
Standalone runner for the Source Ranking Agent.
Loads sources from a previously saved raw_sources.json file,
ranks them, and prints the results.

Usage:
    python scripts/run_ranking.py "Mahatma Gandhi"
    python scripts/run_ranking.py "Elon Musk" --top 20
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import orjson

from agents.source_ranking_agent import SourceRankingAgent
from config.settings import get_settings
from models.source import Source
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import setup_logging


async def run(person_name: str, top_n: int) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging(log_level=settings.log_level, log_dir=settings.logs_dir)

    person_slug = slugify(person_name)
    storage = FileStorage(settings.data_dir)

    # Load previously discovered sources
    raw = await storage.load_sources(person_slug)
    if not raw:
        print(f"No sources found for '{person_name}'. Run run_discovery.py first.")
        return

    sources = [Source(**s) for s in raw]

    state = {
        "person_name": person_name,
        "run_id": "ranking-test",
        "sources": sources,
        "errors": [],
        "stats": {},
    }

    agent = SourceRankingAgent()
    result = await agent.run(state)

    ranked = result["sources"]
    stats = result.get("stats", {})

    # Overwrite the saved file with ranked order
    out_path = await storage.save_sources(person_slug, ranked)

    tier_counts = stats.get("tier_breakdown", {})

    print(f"\n{'='*65}")
    print(f"  Ranking complete for: {person_name}")
    print(f"  Sources ranked      : {len(ranked)}")
    print(f"  Tier breakdown      : T1={tier_counts.get(1,0)} T2={tier_counts.get(2,0)} "
          f"T3={tier_counts.get(3,0)} T4={tier_counts.get(4,0)}")
    print(f"  Saved to            : {out_path}")
    print(f"{'='*65}\n")

    print(f"Top {top_n} sources by final score:\n")
    header = f"  {'#':>3}  {'T':>2}  {'Score':>5}  {'Trust':>5}  {'Rel':>5}  {'Type':<20}  Title"
    print(header)
    print("  " + "-" * (len(header) - 2))

    for i, src in enumerate(ranked[:top_n], 1):
        tier = src.metadata.get("priority_tier", "?")
        final = src.metadata.get("final_score", 0)
        trust = src.trust_score
        rel = src.relevance_score
        src_type = src.source_type[:20]
        title = (src.title or src.url)[:55]
        print(f"  {i:>3}  T{tier}  {final:.3f}  {trust:.3f}  {rel:.3f}  {src_type:<20}  {title}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Source Ranking Agent standalone")
    parser.add_argument("person_name", help='e.g. "Mahatma Gandhi"')
    parser.add_argument("--top", type=int, default=15, help="Show top N sources")
    args = parser.parse_args()
    asyncio.run(run(args.person_name, args.top))


if __name__ == "__main__":
    main()
