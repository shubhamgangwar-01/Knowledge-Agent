"""
Standalone runner for the Video Agent.
Loads already-ranked sources (run_ranking.py first), downloads captions /
transcribes audio for YouTube sources, and saves documents to data/cleaned/.

Usage:
    python scripts/run_video.py "Mahatma Gandhi"
    python scripts/run_video.py "Elon Musk" --max-videos 20
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.video_agent import VideoAgent
from config.settings import get_settings
from models.source import Source
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import setup_logging


async def run(person_name: str, max_videos: int) -> None:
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
    from models.source import SourceType
    video_sources = [s for s in sources if s.source_type in {SourceType.YOUTUBE, SourceType.PODCAST}]

    if not video_sources:
        print(f"No YouTube/podcast sources found for '{person_name}'.")
        return

    print(f"Found {len(video_sources)} video/podcast sources. Processing up to {max_videos}.")

    state = {
        "person_name": person_name,
        "run_id": "video-test",
        "sources": sources,
        "documents": [],
        "errors": [],
        "stats": {},
    }

    agent = VideoAgent(max_videos=max_videos)
    result = await agent.run(state)

    documents = result["documents"]
    stats = result.get("stats", {})

    print(f"\n{'='*65}")
    print(f"  Video processing complete for: {person_name}")
    print(f"  Videos transcribed  : {stats.get('videos_processed', 0)}")
    print(f"  Video errors        : {stats.get('video_errors', 0)}")
    print(f"  Total word count    : {sum(d.word_count for d in documents):,}")
    print(f"  Saved to            : data/cleaned/")
    print(f"{'='*65}\n")

    if documents:
        print("Transcribed videos (first 5):")
        for doc in documents[:5]:
            print(f"  {doc.word_count:>6} words  {doc.title[:60]}")
            print(f"           {doc.url[:70]}")

    errors = [s for s in video_sources if s.scrape_error]
    if errors:
        print(f"\nTop errors ({min(5, len(errors))}):")
        for src in errors[:5]:
            print(f"  {src.url[:60]}")
            print(f"    → {src.scrape_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Video Agent standalone")
    parser.add_argument("person_name", help='e.g. "Mahatma Gandhi"')
    parser.add_argument("--max-videos", type=int, default=20,
                        help="Max videos to process (default 20 for test runs)")
    args = parser.parse_args()
    asyncio.run(run(args.person_name, args.max_videos))


if __name__ == "__main__":
    main()
