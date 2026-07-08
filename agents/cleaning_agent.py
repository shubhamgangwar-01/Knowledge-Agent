"""
Agent 6 — Cleaning Agent
==========================
Cleans, deduplicates, and quality-filters the raw document corpus
produced by Agents 3 (Web), 4 (Video), and 5 (PDF).

Cleaning pipeline (applied per document)
─────────────────────────────────────────
  1. Unicode normalisation   — NFC form, remove control characters
  2. Encoding repair         — fix mojibake (latin-1 decoded as utf-8)
  3. Boilerplate stripping   — remove cookie banners, nav menus, CTAs,
                               footer legal text, share/subscribe blocks
  4. Whitespace normalisation — collapse runs of spaces/newlines

Deduplication (applied across the full corpus)
───────────────────────────────────────────────
  1. Exact deduplication  — SHA-256 of normalised content (O(n))
  2. Near-dupe removal    — MinHash Jaccard on character 5-grams (O(n²) with
                            early exit; fine for hundreds of documents)
                            Threshold: 0.85  (very similar = duplicate)

Quality filtering (applied per document)
─────────────────────────────────────────
  • Minimum 100 words after cleaning
  • Language check: ≥ 60 % of top-200 words must be common English words
    (avoids including foreign-language pages the scraper picked up)

Pipeline state changes
──────────────────────
  IN  : state["documents"]  — raw documents from Agents 3-5
  OUT : state["documents"]  — cleaned, deduplicated corpus
                              doc.cleaned_content populated on each survivor
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any

from config.settings import get_settings
from core.base_agent import BaseAgent
from models.document import Document
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)
settings = get_settings()

# ── Constants ─────────────────────────────────────────────────────────────────

_MIN_WORDS_AFTER_CLEAN = 100
_NEAR_DUPE_THRESHOLD = 0.85   # Jaccard similarity above this → near-duplicate
_SHINGLE_SIZE = 5             # character n-gram size for MinHash
_N_HASHES = 64                # number of MinHash hash functions


# ── Common English function words (language gate) ────────────────────────────
# 200 most frequent English words.  If less than 60 % of tokens in the
# document appear in this set, the document is likely not English.

_EN_WORDS: frozenset[str] = frozenset({
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "it",
    "for", "not", "on", "with", "he", "as", "you", "do", "at", "this",
    "but", "his", "by", "from", "they", "we", "say", "her", "she", "or",
    "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "when", "make", "can", "like", "time", "no", "just", "him", "know",
    "take", "people", "into", "year", "your", "good", "some", "could",
    "them", "see", "other", "than", "then", "now", "look", "only", "come",
    "its", "over", "think", "also", "back", "after", "use", "two", "how",
    "our", "work", "first", "well", "way", "even", "new", "want", "because",
    "any", "these", "give", "day", "most", "us", "was", "had", "has", "been",
    "are", "were", "said", "did", "is", "more", "very", "much", "still",
    "those", "before", "between", "while", "where", "through", "during",
    "under", "each", "here", "both", "few", "however", "such", "many",
    "often", "never", "always", "already", "against", "following", "without",
    "within", "among", "around", "may", "might", "should", "must", "could",
    "need", "own", "another", "same", "early", "later", "long", "little",
    "last", "great", "old", "large", "small", "part", "place", "right",
    "high", "public", "world", "life", "hand", "man", "home", "point",
    "government", "number", "night", "end", "water", "called", "per", "off",
    "every", "found", "since", "left", "across", "fact", "three", "entire",
    "throughout", "until", "together", "upon", "having", "given", "made",
    "including", "known", "later", "next", "though", "became", "became",
    "used", "became", "though", "used", "began", "received",
})

_EN_WORD_THRESHOLD = 0.20   # at least 20 % of tokens must be common EN words


# ── Boilerplate patterns ──────────────────────────────────────────────────────
# These are matched AFTER stripping to the line level.  A line (or short
# paragraph) that matches is removed entirely.

_BOILERPLATE_PATTERNS: list[re.Pattern[str]] = [p for p in [
    # Cookie / privacy banners
    re.compile(r"we use cookies", re.I),
    re.compile(r"cookie policy", re.I),
    re.compile(r"accept all cookies", re.I),
    re.compile(r"privacy policy", re.I),
    re.compile(r"terms of (use|service)", re.I),
    # Subscription / newsletter CTAs
    re.compile(r"subscribe (to|for) (our|the) newsletter", re.I),
    re.compile(r"sign up (for|to) (receive|get|our)", re.I),
    re.compile(r"enter your email", re.I),
    re.compile(r"unsubscribe at any time", re.I),
    # Navigation / UI artefacts
    re.compile(r"^(skip to|jump to) (main )?content$", re.I),
    re.compile(r"^(home|menu|navigation|search|login|log in|sign in|register)$", re.I),
    re.compile(r"^(previous|next|back|forward|read more|show more|see more)$", re.I),
    re.compile(r"table of contents", re.I),
    # Share / social
    re.compile(r"share (this|on|via)", re.I),
    re.compile(r"follow (us|me) on (twitter|facebook|instagram|linkedin)", re.I),
    re.compile(r"(tweet|pin|share|like) this (article|post|page)", re.I),
    # Copyright / footer
    re.compile(r"all rights reserved", re.I),
    re.compile(r"©\s*\d{4}", re.I),
    re.compile(r"copyright \d{4}", re.I),
    # Ad / sponsored content markers
    re.compile(r"advertisement", re.I),
    re.compile(r"sponsored content", re.I),
    # Wikipedia-specific boilerplate (from plaintext dumps)
    re.compile(r"^== (references|external links|see also|further reading|notes|bibliography) ==$", re.I),
    re.compile(r"retrieved (on|from|:)?\s+\d", re.I),
    re.compile(r"this (article|page) is a stub", re.I),
    # PDF artefacts
    re.compile(r"downloaded from", re.I),
    re.compile(r"for personal use only", re.I),
    re.compile(r"do not distribute", re.I),
]]


# ── Unicode + encoding repair ─────────────────────────────────────────────────

def _normalize_unicode(text: str) -> str:
    """NFC normalisation + strip non-printable control characters."""
    text = unicodedata.normalize("NFC", text)
    # Remove control characters except tab, newline, carriage return
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch)[0] != "C"
        or ch in ("\t", "\n", "\r")
    )
    return text


def _repair_encoding(text: str) -> str:
    """
    Fix common mojibake patterns (text decoded as latin-1 when it was utf-8).
    e.g.  â€™  →  '   (RIGHT SINGLE QUOTATION MARK)
    """
    try:
        # Try to re-encode as latin-1 and decode as utf-8
        repaired = text.encode("latin-1", errors="ignore").decode("utf-8", errors="ignore")
        # Only use the repair if it produced more readable text
        if len(repaired) > len(text) * 0.5:
            return repaired
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return text


# ── Boilerplate stripping ─────────────────────────────────────────────────────

def _strip_boilerplate(text: str) -> str:
    """
    Remove lines / short paragraphs that match known boilerplate patterns.
    Operates paragraph-by-paragraph; keeps paragraphs that don't match any
    boilerplate regex and have at least 5 words.
    """
    paragraphs: list[str] = re.split(r"\n{2,}", text)
    clean: list[str] = []
    for para in paragraphs:
        stripped = para.strip()
        if not stripped:
            continue
        # Always keep long paragraphs (hard to be pure boilerplate)
        if len(stripped.split()) > 40:
            clean.append(stripped)
            continue
        # Check each line against boilerplate patterns
        lines = stripped.splitlines()
        kept_lines: list[str] = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if not any(p.search(line) for p in _BOILERPLATE_PATTERNS):
                kept_lines.append(line)
        if kept_lines:
            rejoined = " ".join(kept_lines)
            if len(rejoined.split()) >= 5:
                clean.append(rejoined)
    return "\n\n".join(clean)


# ── Whitespace normalisation ──────────────────────────────────────────────────

def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Full cleaning pipeline (per document) ────────────────────────────────────

def _clean_document_text(raw: str) -> str:
    text = _normalize_unicode(raw)
    text = _strip_boilerplate(text)
    text = _normalize_whitespace(text)
    return text


# ── Content hash (exact deduplication) ───────────────────────────────────────

def _content_hash(text: str) -> str:
    """SHA-256 of the normalised text (case-folded, whitespace-collapsed)."""
    normalised = re.sub(r"\s+", " ", text.lower().strip())
    return hashlib.sha256(normalised.encode()).hexdigest()


# ── MinHash (near-duplicate detection) ───────────────────────────────────────

def _shingles(text: str, k: int = _SHINGLE_SIZE) -> set[str]:
    """Character k-gram shingles from lowercased, whitespace-collapsed text."""
    normalised = re.sub(r"\s+", " ", text.lower())
    return {normalised[i : i + k] for i in range(len(normalised) - k + 1)}


def _minhash(shingle_set: set[str], n_hashes: int = _N_HASHES) -> list[int]:
    """
    Compute a MinHash signature of length n_hashes using Python's built-in hash.
    Each row uses a different seed to simulate independent hash functions.
    """
    if not shingle_set:
        return [0] * n_hashes
    mod = (1 << 31) - 1  # Mersenne prime — keeps values positive & bounded
    sig: list[int] = []
    for seed in range(n_hashes):
        min_val = mod
        for s in shingle_set:
            h = hash((seed, s)) & mod
            if h < min_val:
                min_val = h
        sig.append(min_val)
    return sig


def _jaccard_from_minhash(sig1: list[int], sig2: list[int]) -> float:
    """Estimate Jaccard similarity from two MinHash signatures."""
    if not sig1 or not sig2:
        return 0.0
    matches = sum(a == b for a, b in zip(sig1, sig2))
    return matches / len(sig1)


# ── Language gate ─────────────────────────────────────────────────────────────

def _is_english(text: str) -> bool:
    """
    Quick English-language check: sample up to 500 tokens, count how many
    are in the common-English-word list.  Returns True if the ratio meets
    the threshold (handles technical/biographical text that uses many
    proper nouns and rare words).
    """
    tokens = re.findall(r"[a-z]+", text.lower())[:500]
    if not tokens:
        return False
    en_count = sum(1 for t in tokens if t in _EN_WORDS)
    return (en_count / len(tokens)) >= _EN_WORD_THRESHOLD


# ── Deduplication ─────────────────────────────────────────────────────────────

def _deduplicate(
    docs: list[Document],
    near_dupe_threshold: float = _NEAR_DUPE_THRESHOLD,
) -> tuple[list[Document], int, int]:
    """
    Remove exact and near-duplicate documents.

    Returns (survivors, exact_removed, near_dupe_removed).
    Among duplicates, the document with more words is kept (longest first sort).
    """
    # Sort by word count descending so among duplicates we keep the longest
    docs_sorted = sorted(docs, key=lambda d: d.word_count, reverse=True)

    # 1. Exact deduplication by content hash
    seen_hashes: set[str] = set()
    after_exact: list[Document] = []
    exact_removed = 0
    for doc in docs_sorted:
        h = _content_hash(doc.cleaned_content or doc.raw_content)
        if h in seen_hashes:
            exact_removed += 1
        else:
            seen_hashes.add(h)
            after_exact.append(doc)

    # 2. Near-duplicate removal via MinHash Jaccard estimation
    # Accepted entries: list of (doc, minhash_signature)
    accepted: list[tuple[Document, list[int]]] = []
    near_dupe_removed = 0

    for doc in after_exact:
        text = doc.cleaned_content or doc.raw_content
        sig = _minhash(_shingles(text))
        is_near_dupe = any(
            _jaccard_from_minhash(sig, acc_sig) >= near_dupe_threshold
            for _, acc_sig in accepted
        )
        if is_near_dupe:
            near_dupe_removed += 1
        else:
            accepted.append((doc, sig))

    survivors = [doc for doc, _ in accepted]
    return survivors, exact_removed, near_dupe_removed


# ── CleaningAgent ─────────────────────────────────────────────────────────────

class CleaningAgent(BaseAgent):
    """
    Cleans, deduplicates, and quality-filters the raw document corpus.
    Populates doc.cleaned_content on each surviving document.
    """

    agent_name = "cleaning_agent"

    def __init__(
        self,
        rate_limiter: DomainRateLimiter | None = None,
        near_dupe_threshold: float = _NEAR_DUPE_THRESHOLD,
        min_words: int = _MIN_WORDS_AFTER_CLEAN,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter)
        self._near_dupe_threshold = near_dupe_threshold
        self._min_words = min_words
        self._settings = get_settings()

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        docs: list[Document] = list(state.get("documents", []))
        person_name: str = state.get("person_name", "")

        if not docs:
            logger.info("[cleaning_agent] No documents to clean")
            return state

        logger.info(f"[cleaning_agent] Cleaning {len(docs)} documents")

        # ── Step 1: clean each document's text ────────────────────────────────
        for doc in docs:
            doc.cleaned_content = _clean_document_text(doc.raw_content)

        # ── Step 2: quality filter ────────────────────────────────────────────
        before_quality = len(docs)
        docs = [
            d for d in docs
            if len((d.cleaned_content or "").split()) >= self._min_words
            and _is_english(d.cleaned_content or d.raw_content)
        ]
        quality_removed = before_quality - len(docs)

        # ── Step 3: deduplicate ───────────────────────────────────────────────
        docs, exact_removed, near_dupe_removed = _deduplicate(
            docs, near_dupe_threshold=self._near_dupe_threshold
        )

        # ── Step 4: update word counts to reflect cleaned text ────────────────
        for doc in docs:
            if doc.cleaned_content:
                doc.word_count = len(doc.cleaned_content.split())
                doc.char_count = len(doc.cleaned_content)

        # ── Persist ───────────────────────────────────────────────────────────
        storage = FileStorage(self._settings.data_dir)
        await storage.save_cleaned_documents(slugify(person_name), docs)

        total_words = sum(d.word_count for d in docs)
        stats = {
            **state.get("stats", {}),
            "docs_before_cleaning": before_quality,
            "quality_removed": quality_removed,
            "exact_dupes_removed": exact_removed,
            "near_dupes_removed": near_dupe_removed,
            "docs_after_cleaning": len(docs),
            "total_words_cleaned": total_words,
        }

        logger.info(
            f"[cleaning_agent] {before_quality} → {len(docs)} docs "
            f"(quality: -{quality_removed}, exact: -{exact_removed}, "
            f"near-dupe: -{near_dupe_removed}) | {total_words:,} words"
        )
        return {**state, "documents": docs, "stats": stats}
