"""
Standalone runner for the PDF Agent.
Loads already-ranked sources (run_ranking.py first), downloads and extracts
text from PDF sources, and saves documents to data/cleaned/.

Usage:
    python scripts/run_pdf.py "Mahatma Gandhi"
    python scripts/run_pdf.py "Elon Musk" --max-pdfs 20
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from agents.pdf_agent import PDFAgent
from config.settings import get_settings
from models.source import Source, SourceType
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import setup_logging

_PDF_TYPES = {SourceType.PDF_DOCUMENT, SourceType.BOOK}
_REDIRECT_MARKER = "PDFAgent"


async def run(person_name: str, max_pdfs: int) -> None:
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
    pdf_sources = [
        s for s in sources
        if s.source_type in _PDF_TYPES
        or (s.scrape_error and _REDIRECT_MARKER in s.scrape_error)
    ]

    if not pdf_sources:
        print(f"No PDF/book sources found for '{person_name}'.")
        return

    print(f"Found {len(pdf_sources)} PDF/book sources. Processing up to {max_pdfs}.")

    state = {
        "person_name": person_name,
        "run_id": "pdf-test",
        "sources": sources,
        "documents": [],
        "errors": [],
        "stats": {},
    }

    agent = PDFAgent(max_pdfs=max_pdfs)
    result = await agent.run(state)

    documents = result["documents"]
    stats = result.get("stats", {})

    print(f"\n{'='*65}")
    print(f"  PDF processing complete for: {person_name}")
    print(f"  PDFs extracted      : {stats.get('pdfs_processed', 0)}")
    print(f"  PDF errors          : {stats.get('pdf_errors', 0)}")
    print(f"  Total word count    : {sum(d.word_count for d in documents):,}")
    print(f"  Saved to            : data/cleaned/")
    print(f"{'='*65}\n")

    if documents:
        print("Extracted PDFs (first 5):")
        for doc in documents[:5]:
            print(f"  {doc.word_count:>6} words  {doc.title[:60]}")
            print(f"           {doc.url[:70]}")

    errors = [s for s in pdf_sources if s.scrape_error and _REDIRECT_MARKER not in s.scrape_error]
    if errors:
        print(f"\nTop errors ({min(5, len(errors))}):")
        for src in errors[:5]:
            print(f"  {src.url[:60]}")
            print(f"    → {src.scrape_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PDF Agent standalone")
    parser.add_argument("person_name", help='e.g. "Mahatma Gandhi"')
    parser.add_argument("--max-pdfs", type=int, default=20,
                        help="Max PDFs to process (default 20 for test runs)")
    args = parser.parse_args()
    asyncio.run(run(args.person_name, args.max_pdfs))


if __name__ == "__main__":
    main()
