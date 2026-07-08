"""
Agent 10 — Verification Agent
================================
Quality-gates QA pairs before they enter the final SFT dataset.

Verification checks (deterministic — no LLM needed)
─────────────────────────────────────────────────────
  1. Evidence grounding   — answer must share significant lexical overlap with
                            the evidence sentences extracted from the source
  2. Person name presence — person's name (or a known alias) must appear in
                            either the question or the answer
  3. Answer length        — reject answers shorter than min_answer_words or
                            longer than max_answer_words
  4. Question quality     — question must end with "?" and contain ≥ 5 words
  5. No hallucination markers — reject if answer contains known hedging phrases
                                that signal invented content
  6. Confidence floor     — reject pairs below confidence_threshold

Pairs that pass all checks have verified=True and a final confidence score.
Pairs that fail are dropped (not added to state["verified_qa_pairs"]).

Pipeline state changes
──────────────────────
  IN  : state["qa_pairs"]          — generated QA pairs
  OUT : state["verified_qa_pairs"] — subset that passed all checks
"""

from __future__ import annotations

import re
from typing import Any

from config.settings import get_settings
from core.base_agent import BaseAgent
from models.qa_pair import QAPair
from storage.file_storage import FileStorage
from utils.helpers import slugify
from utils.logger import get_logger
from utils.rate_limiter import DomainRateLimiter

logger = get_logger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

_MIN_ANSWER_WORDS = 15
_MAX_ANSWER_WORDS = 500
_MIN_QUESTION_WORDS = 5
_EVIDENCE_OVERLAP_THRESHOLD = 0.15   # Jaccard on word tokens
_CONFIDENCE_FLOOR = 0.5

# Phrases that suggest the model is making things up
_HALLUCINATION_MARKERS: list[re.Pattern[str]] = [
    re.compile(r"I (don't|do not) (know|have|recall)", re.I),
    re.compile(r"I (can't|cannot) (say|confirm|verify|remember)", re.I),
    re.compile(r"I (am|'m) not sure", re.I),
    re.compile(r"I (have|had) no (information|knowledge|recollection)", re.I),
    re.compile(r"as an AI", re.I),
    re.compile(r"I (was|am) (programmed|trained|designed)", re.I),
    re.compile(r"my (training|knowledge) (data|cutoff)", re.I),
    re.compile(r"I (cannot|can't) (access|retrieve)", re.I),
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def _word_tokens(text: str) -> set[str]:
    """Lowercase alphabetic tokens, length ≥ 3 (skips stopwords implicitly)."""
    return {w for w in re.findall(r"[a-z]{3,}", text.lower())}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _evidence_overlap(answer: str, evidence: list[str]) -> float:
    """
    Compute maximum Jaccard overlap between the answer and any evidence sentence.
    """
    if not evidence:
        return 0.0
    ans_tokens = _word_tokens(answer)
    return max(_jaccard(ans_tokens, _word_tokens(ev)) for ev in evidence)


def _contains_person_name(text: str, person_name: str) -> bool:
    """
    Check if the text contains the person's name or a first-name reference.
    Handles "Mahatma Gandhi" → also checks "Gandhi", "Mahatma".
    """
    lower = text.lower()
    parts = person_name.lower().split()
    return any(part in lower for part in parts if len(part) > 2)


def _has_hallucination_marker(text: str) -> bool:
    return any(p.search(text) for p in _HALLUCINATION_MARKERS)


# ── Verification checks ───────────────────────────────────────────────────────

def _check_question(pair: QAPair) -> str | None:
    """Return failure reason string, or None if check passes."""
    q = pair.question.strip()
    if not q.endswith("?"):
        return "question does not end with ?"
    if len(q.split()) < _MIN_QUESTION_WORDS:
        return f"question too short ({len(q.split())} words)"
    return None


def _check_answer_length(pair: QAPair) -> str | None:
    words = len(pair.answer.split())
    if words < _MIN_ANSWER_WORDS:
        return f"answer too short ({words} words)"
    if words > _MAX_ANSWER_WORDS:
        return f"answer too long ({words} words)"
    return None


def _check_evidence_grounding(pair: QAPair) -> str | None:
    overlap = _evidence_overlap(pair.answer, pair.evidence)
    if overlap < _EVIDENCE_OVERLAP_THRESHOLD:
        return f"low evidence overlap ({overlap:.2f} < {_EVIDENCE_OVERLAP_THRESHOLD})"
    return None


def _check_person_name(pair: QAPair) -> str | None:
    combined = pair.question + " " + pair.answer
    if not _contains_person_name(combined, pair.person_name):
        return "neither question nor answer mentions the person"
    return None


def _check_hallucination(pair: QAPair) -> str | None:
    if _has_hallucination_marker(pair.answer):
        return "answer contains hallucination marker"
    return None


def _check_confidence(pair: QAPair, floor: float) -> str | None:
    if pair.confidence < floor:
        return f"confidence too low ({pair.confidence:.2f} < {floor})"
    return None


def _verify_pair(
    pair: QAPair,
    confidence_floor: float = _CONFIDENCE_FLOOR,
) -> tuple[bool, str]:
    """
    Run all checks on a QAPair.
    Returns (passed: bool, reason: str).
    """
    checks = [
        _check_question(pair),
        _check_answer_length(pair),
        _check_hallucination(pair),
        _check_confidence(pair, confidence_floor),
        _check_evidence_grounding(pair),
        _check_person_name(pair),
    ]
    failures = [c for c in checks if c is not None]
    if failures:
        return False, "; ".join(failures)
    return True, "ok"


# ── Confidence scoring ────────────────────────────────────────────────────────

def _score_confidence(pair: QAPair) -> float:
    """
    Compute a composite confidence score [0, 1] for a QAPair.
    Components:
      40% — evidence overlap (how well the answer is grounded)
      30% — answer length score (penalise very short or very long)
      30% — base confidence from the originating KnowledgeItem
    """
    overlap = _evidence_overlap(pair.answer, pair.evidence)
    overlap_score = min(overlap / 0.4, 1.0)   # normalise to 0-1, cap at 0.4

    words = len(pair.answer.split())
    # Peak at 100 words; ramp down for very short or very long answers
    if words < _MIN_ANSWER_WORDS:
        length_score = words / _MIN_ANSWER_WORDS
    elif words > 200:
        length_score = max(0.5, 1.0 - (words - 200) / 600)
    else:
        length_score = 1.0

    base = max(0.0, min(1.0, pair.confidence))

    return round(0.4 * overlap_score + 0.3 * length_score + 0.3 * base, 4)


# ── VerificationAgent ─────────────────────────────────────────────────────────

class VerificationAgent(BaseAgent):
    """
    Deterministic quality gate for generated QA pairs.
    Populates pair.verified and pair.confidence on passing pairs.
    """

    agent_name = "verification_agent"

    def __init__(
        self,
        rate_limiter: DomainRateLimiter | None = None,
        confidence_floor: float = _CONFIDENCE_FLOOR,
        min_answer_words: int = _MIN_ANSWER_WORDS,
        max_answer_words: int = _MAX_ANSWER_WORDS,
        evidence_overlap_threshold: float = _EVIDENCE_OVERLAP_THRESHOLD,
    ) -> None:
        super().__init__(rate_limiter=rate_limiter)
        self._confidence_floor = confidence_floor
        self._min_answer_words = min_answer_words
        self._max_answer_words = max_answer_words
        self._evidence_overlap_threshold = evidence_overlap_threshold
        self._cfg = get_settings()

    async def execute(self, state: dict[str, Any]) -> dict[str, Any]:
        pairs: list[QAPair] = state.get("qa_pairs", [])
        person_name: str = state.get("person_name", "")
        existing_verified: list[QAPair] = list(state.get("verified_qa_pairs", []))

        if not pairs:
            logger.info("[verification_agent] No QA pairs to verify")
            return {**state, "verified_qa_pairs": existing_verified}

        logger.info(f"[verification_agent] Verifying {len(pairs)} QA pairs")

        passed: list[QAPair] = []
        failed: list[tuple[QAPair, str]] = []

        for pair in pairs:
            # Update confidence score before checking the floor
            pair.confidence = _score_confidence(pair)

            ok, reason = _verify_pair(
                pair,
                confidence_floor=self._confidence_floor,
            )
            if ok:
                pair.verified = True
                passed.append(pair)
            else:
                failed.append((pair, reason))

        all_verified = existing_verified + passed

        # Persist the verified subset as the final SFT dataset
        storage = FileStorage(self._cfg.data_dir)
        await storage.save_sft_dataset(slugify(person_name), all_verified)
        await storage.save_qa_dataset(slugify(person_name), all_verified)

        fail_reasons: dict[str, int] = {}
        for _, reason in failed:
            for part in reason.split("; "):
                key = part.split("(")[0].strip()
                fail_reasons[key] = fail_reasons.get(key, 0) + 1

        stats = {
            **state.get("stats", {}),
            "qa_pairs_verified": len(passed),
            "qa_pairs_rejected": len(failed),
            "verification_pass_rate": round(len(passed) / len(pairs), 3) if pairs else 0.0,
            "rejection_reasons": fail_reasons,
        }

        logger.info(
            f"[verification_agent] {len(passed)}/{len(pairs)} passed "
            f"({stats['verification_pass_rate']:.0%}) | "
            f"Rejections: {fail_reasons}"
        )
        return {**state, "verified_qa_pairs": all_verified, "stats": stats}
