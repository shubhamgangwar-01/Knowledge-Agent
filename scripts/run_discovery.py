"""
Standalone runner for the Discovery Agent.
Use this to test discovery in isolation before running the full pipeline.

Usage:
    python scripts/run_discovery.py "Elon Musk"
    python scripts/run_discovery.py "Marie Curie" --max-sources 100
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

# Make project root importable regardless of cwd
sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.discovery_agent import DiscoveryAgent
from config.settings import get_settings
from core.state import make_initial_state
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import setup_logging


async def run(person_name: str, max_sources: int) -> None:
    settings = get_settings()
    settings.ensure_dirs()
    setup_logging(log_level=settings.log_level, log_dir=settings.logs_dir)

    state = make_initial_state(person_name=person_name, run_id="discovery-test")

    agent = DiscoveryAgent()
    result = await agent.run(state)

    sources = result.get("sources", [])
    person_slug = slugify(person_name)

    storage = FileStorage(settings.data_dir)
    out_path = await storage.save_sources(person_slug, sources[:max_sources])

    print(f"\n{'='*60}")
    print(f"  Discovery complete for: {person_name}")
    print(f"  Sources found       : {len(sources)}")
    print(f"  Output saved to     : {out_path}")
    print(f"  Errors              : {result.get('errors', [])}")
    print(f"{'='*60}\n")

    if sources:
        print("Top 10 sources by trust level:")
        for i, src in enumerate(sources[:10], 1):
            print(f"  {i:2}. [{src.trust_level}] [{src.source_type:20}] {src.title[:60]}")
            print(f"       {src.url[:80]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Discovery Agent standalone")
    parser.add_argument("person_name", help='Person to research, e.g. "Elon Musk"')
    parser.add_argument("--max-sources", type=int, default=500)
    args = parser.parse_args()

    asyncio.run(run(args.person_name, args.max_sources))


if __name__ == "__main__":
    main()
