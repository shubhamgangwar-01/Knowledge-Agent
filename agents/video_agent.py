"""
Agent 4 — Video Agent
======================
Downloads captions/transcripts from YouTube videos and converts them into
clean Document objects ready for the chunking pipeline.

Processing strategy per video
──────────────────────────────
  1. yt-dlp  → try to pull auto-generated or manual VTT/SRT captions
  2. Whisper → if no captions and openai-whisper is installed, transcribe audio
  3. Skip    → mark source with error if neither is available

Source types this agent handles
────────────────────────────────
  ✅ YOUTUBE
  ✅ PODCAST  (audio-only; Whisper path only)

Pipeline state changes
──────────────────────
  IN  : state["sources"]   (all sources; agent filters to VIDEO_TYPES)
  OUT : state["documents"] (list[Document] — caption/transcript text)
        state["sources"]   (scraped / scrape_error flags updated in-place)
"""

from __future__ import annotations

import asyncio
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from config.settings import get_settings
from core.base_agent import BaseAgent
from models.document import Document
from models.source import Source, SourceType
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)
settings = get_settings()

_EXECUTOR = ThreadPoolExecutor(max_workers=2)

# ── Constants ─────────────────────────────────────────────────────────────────

_VIDEO_TYPES: frozenset[str] = frozenset({
    SourceType.YOUTUBE,
    SourceType.PODCAST,
})

# Minimum useful transcript length (characters)
_MIN_TRANSCRIPT_CHARS = 300

# Caption preference order passed to yt-dlp
_CAPTION_LANGS = ["en", "en-US", "en-GB"]


# ── VTT / SRT parsing ─────────────────────────────────────────────────────────

# Matches VTT timestamp lines like:  00:00:01.000 --> 00:00:04.000
_VTT_TIMESTAMP_RE = re.compile(r"^\d{2}:\d{2}:\d{2}[.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[.,]\d{3}")
# SRT uses a sequence number line before the timestamp
_SRT_SEQ_RE = re.compile(r"^\d+$")
# HTML tags that sometimes appear in VTT cues
_TAG_RE = re.compile(r"<[^>]+>")


# VTT metadata header lines: "Key: Value" format before the first cue
_VTT_META_RE = re.compile(r"^[\w-]+: .+")


def _parse_vtt(text: str) -> str:
    """
    Convert a VTT (WebVTT) or SRT caption file to clean running prose.
    Deduplicates consecutive identical lines (common in auto-generated captions).
    """
    lines: list[str] = []
    last_line = ""
    in_header = True  # everything before the first timestamp is header/metadata
    for raw in text.splitlines():
        raw = raw.strip()
        if not raw:
            continue
        # Detect first timestamp to leave header mode
        if _VTT_TIMESTAMP_RE.match(raw) or _SRT_SEQ_RE.match(raw):
            in_header = False
            continue
        # Skip file header and metadata lines (WEBVTT, NOTE, Kind:, Language:, ...)
        if in_header or raw.startswith("WEBVTT") or raw.startswith("NOTE"):
            continue
        if _VTT_META_RE.match(raw):
            continue
        # Strip HTML tags (position annotations, voice tags, etc.)
        clean = _TAG_RE.sub("", raw).strip()
        if not clean:
            continue
        # Deduplicate identical adjacent cues (very common in auto-captions)
        if clean != last_line:
            lines.append(clean)
            last_line = clean

    return " ".join(lines)


def _clean_transcript(text: str) -> str:
    """Normalize whitespace and punctuation in transcript text."""
    # Collapse multiple spaces/tabs
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ blank lines to 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── yt-dlp caption extraction (sync, runs in executor) ───────────────────────

def _fetch_captions_ytdlp(url: str) -> tuple[str, str]:
    """
    Download captions for a YouTube URL using yt-dlp.

    Returns (title, transcript_text).  Raises ValueError if no captions found.
    Runs synchronously — must be called via run_in_executor.
    """
    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("yt-dlp not installed") from exc

    with tempfile.TemporaryDirectory() as tmpdir:
        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": _CAPTION_LANGS,
            "subtitlesformat": "vtt",
            "outtmpl": str(Path(tmpdir) / "%(id)s.%(ext)s"),
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

        if info is None:
            raise ValueError("yt-dlp returned None for URL")

        title: str = info.get("title") or url

        # Find the downloaded VTT file
        vtt_files = list(Path(tmpdir).glob("*.vtt"))
        if not vtt_files:
            raise ValueError("No captions available for this video")

        # Prefer manual subs (shortest filename = no language qualifier appended)
        vtt_files.sort(key=lambda p: len(p.name))
        raw_vtt = vtt_files[0].read_text(encoding="utf-8", errors="replace")
        transcript = _parse_vtt(raw_vtt)

        if len(transcript) < _MIN_TRANSCRIPT_CHARS:
            raise ValueError(f"Caption text too short ({len(transcript)} chars)")

        return title, transcript


# ── Whisper transcription (sync, runs in executor) ────────────────────────────

def _transcribe_with_whisper(url: str) -> tuple[str, str]:
    """
    Download audio and transcribe with openai-whisper.

    Returns (title, transcript_text).  Raises RuntimeError if whisper unavailable.
    Runs synchronously — must be called via run_in_executor.
    """
    try:
        import whisper  # type: ignore
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError("whisper or yt-dlp not installed") from exc

    with tempfile.TemporaryDirectory() as tmpdir:
        audio_path = str(Path(tmpdir) / "audio.%(ext)s")
        ydl_opts: dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "format": "bestaudio/best",
            "outtmpl": audio_path,
            "postprocessors": [{
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "128",
            }],
        }

        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

        if info is None:
            raise ValueError("yt-dlp returned None for audio download")

        title: str = info.get("title") or url
        mp3_files = list(Path(tmpdir).glob("*.mp3"))
        if not mp3_files:
            raise ValueError("Audio download produced no MP3 file")

        model = whisper.load_model("base")
        result = model.transcribe(str(mp3_files[0]))
        transcript = _clean_transcript(result.get("text", ""))

        if len(transcript) < _MIN_TRANSCRIPT_CHARS:
            raise ValueError(f"Whisper transcript too short ({len(transcript)} chars)")

        return title, transcript


# ── Async wrapper ─────────────────────────────────────────────────────────────

async def _get_transcript(url: str) -> tuple[str, str]:
    """
    Try captions first; fall back to Whisper.
    Returns (title, transcript_text) or raises.
    """
    loop = asyncio.get_event_loop()

    # 1. yt-dlp caption path (fast, no audio download)
    try:
        title, transcript = await loop.run_in_executor(
            _EXECUTOR, _fetch_captions_ytdlp, url
        )
        logger.debug(f"Captions fetched via yt-dlp for {url[:60]}")
        return title, transcript
    except Exception as caption_err:
        logger.debug(f"Caption fetch failed for {url[:60]}: {caption_err}")

    # 2. Whisper fallback (slow — downloads audio and runs ASR)
    try:
        title, transcript = await loop.run_in_executor(
            _EXECUTOR, _transcribe_with_whisper, url
        )
        logger.debug(f"Whisper transcription done for {url[:60]}")
        return title, transcript
    except Exception as whisper_err:
        raise ValueError(
            f"No captions and Whisper unavailable: {whisper_err}"
        ) from whisper_err


# ── VideoAgent ────────────────────────────────────────────────────────────────

class VideoAgent(BaseAgent):
    """
    Downloads and transcribes YouTube/podcast sources.
    Adds Document objects (with transcript as raw_content) to state["documents"].
    """

    agent_name = "video_agent"

    def __init__(
        self,
        rate_limiter: DomainRateLimiter | None = None,
        max_videos: int = 50,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter)
        self._max_videos = max_videos
        self._settings = get_settings()

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        sources: list[Source] = state.get("sources", [])
        person_name: str = state.get("person_name", "")
        existing_docs: list[Document] = list(state.get("documents", []))

        # Filter to video sources not yet processed
        video_sources = [
            s for s in sources
            if s.source_type in _VIDEO_TYPES and not s.scraped
        ]

        if not video_sources:
            logger.info("[video_agent] No video sources to process")
            return {**state, "documents": existing_docs}

        # Sort by priority tier (T1 first), cap
        video_sources.sort(key=lambda s: s.metadata.get("priority_tier", 4))
        video_sources = video_sources[: self._max_videos]

        logger.info(f"[video_agent] Processing {len(video_sources)} video sources")

        # Process videos with bounded concurrency (yt-dlp is CPU/network heavy)
        semaphore = asyncio.Semaphore(3)
        tasks = [
            self._process_video(src, person_name, semaphore)
            for src in video_sources
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        new_docs: list[Document] = [r for r in results if isinstance(r, Document)]

        # Persist incrementally
        storage = FileStorage(self._settings.data_dir)
        if new_docs:
            await storage.save_documents(slugify(person_name), existing_docs + new_docs)

        stats = {
            **state.get("stats", {}),
            "videos_processed": len(new_docs),
            "video_errors": sum(1 for r in results if not isinstance(r, Document)),
        }

        logger.info(
            f"[video_agent] Done: {len(new_docs)}/{len(video_sources)} transcripts"
        )
        return {**state, "documents": existing_docs + new_docs, "stats": stats}

    async def _process_video(
        self,
        source: Source,
        person_name: str,
        semaphore: asyncio.Semaphore,
    ) -> Document:
        """
        Download and parse transcript for one video source.
        Updates source.scraped / source.scrape_error in-place.
        Returns a Document on success; raises on failure.
        """
        async with semaphore:
            try:
                title, transcript = await _get_transcript(source.url)
                cleaned = _clean_transcript(transcript)

                doc = Document(
                    source_id=source.source_id,
                    url=source.url,
                    title=title or source.title,
                    person_name=person_name,
                    raw_content=cleaned,
                    metadata={
                        "source_type": source.source_type,
                        "priority_tier": source.metadata.get("priority_tier", 4),
                        "transcript_method": "captions",
                    },
                )
                source.scraped = True
                logger.debug(
                    f"[video_agent] ✓ {doc.word_count} words | {source.url[:60]}"
                )
                return doc

            except Exception as exc:
                source.scrape_error = str(exc)[:200]
                logger.debug(f"[video_agent] ✗ {source.url[:60]}: {exc}")
                raise
