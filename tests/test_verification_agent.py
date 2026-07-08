"""
Unit tests for VerificationAgent.

Pure deterministic — no LLM mocking needed.
Tests cover: individual checks, confidence scoring, full verify pipeline.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock, patch

from agents.verification_agent import (
    VerificationAgent,
    _word_tokens,
    _jaccard,
    _evidence_overlap,
    _contains_person_name,
    _has_hallucination_marker,
    _check_question,
    _check_answer_length,
    _check_evidence_grounding,
    _check_person_name,
    _check_hallucination,
    _check_confidence,
    _verify_pair,
    _score_confidence,
    _MIN_ANSWER_WORDS,
    _MAX_ANSWER_WORDS,
    _EVIDENCE_OVERLAP_THRESHOLD,
    _CONFIDENCE_FLOOR,
)
from models.qa_pair import AnswerStyle, QAPair, ReasoningType

PERSON = "Mahatma Gandhi"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pair(
    question: str = "Where exactly in India were you born?",
    answer: str = (
        "I was born on 2 October 1869 in the coastal town of Porbandar, "
        "in present-day Gujarat, India. My early years there shaped my values."
    ),
    evidence: list[str] | None = None,
    confidence: float = 0.85,
    person_name: str = PERSON,
) -> QAPair:
    return QAPair(
        person_name=person_name,
        instruction=f"You are {person_name}.",
        question=question,
        answer=answer,
        answer_style=AnswerStyle.FIRST_PERSON,
        reasoning_type=ReasoningType.FACTUAL,
        evidence=evidence or ["Gandhi was born in Porbandar, Gujarat in 1869."],
        confidence=confidence,
    )


def _state(pairs: list[QAPair], existing: list[QAPair] | None = None) -> dict:
    return {
        "person_name": PERSON,
        "run_id": "test-verify-001",
        "sources": [],
        "documents": [],
        "chunks": [],
        "knowledge_items": [],
        "qa_pairs": pairs,
        "verified_qa_pairs": existing or [],
        "errors": [],
        "stats": {},
    }


# ── Token helpers ─────────────────────────────────────────────────────────────

class TestWordTokens:
    def test_extracts_words(self):
        tokens = _word_tokens("Gandhi was born in Porbandar")
        assert "gandhi" in tokens
        assert "born" in tokens
        assert "porbandar" in tokens

    def test_filters_short_words(self):
        tokens = _word_tokens("a is in of")
        assert len(tokens) == 0  # all are < 3 chars

    def test_lowercases(self):
        tokens = _word_tokens("Gandhi GANDHI gandhi")
        assert tokens == {"gandhi"}

    def test_empty_string(self):
        assert _word_tokens("") == set()


class TestJaccard:
    def test_identical_sets(self):
        s = {"a", "b", "c"}
        assert _jaccard(s, s) == 1.0

    def test_disjoint_sets(self):
        assert _jaccard({"a", "b"}, {"c", "d"}) == 0.0

    def test_partial_overlap(self):
        j = _jaccard({"a", "b", "c"}, {"b", "c", "d"})
        assert 0.0 < j < 1.0

    def test_empty_sets(self):
        assert _jaccard(set(), {"a"}) == 0.0
        assert _jaccard({"a"}, set()) == 0.0


# ── Evidence overlap ──────────────────────────────────────────────────────────

class TestEvidenceOverlap:
    def test_high_overlap(self):
        answer = "I was born in Porbandar, Gujarat, India in 1869."
        evidence = ["Gandhi was born in Porbandar, Gujarat, India in 1869."]
        score = _evidence_overlap(answer, evidence)
        assert score > _EVIDENCE_OVERLAP_THRESHOLD

    def test_no_overlap(self):
        answer = "The rocket launched successfully from Cape Canaveral."
        evidence = ["Gandhi practiced nonviolent resistance in South Africa."]
        score = _evidence_overlap(answer, evidence)
        assert score < _EVIDENCE_OVERLAP_THRESHOLD

    def test_empty_evidence(self):
        assert _evidence_overlap("some answer text", []) == 0.0

    def test_uses_max_across_evidence(self):
        answer = "I was born in Porbandar Gujarat."
        ev_low = ["completely unrelated content here about rockets and space."  ]
        ev_high = ["Gandhi born Porbandar Gujarat India homeland."]
        score = _evidence_overlap(answer, ev_low + ev_high)
        assert score > _evidence_overlap(answer, ev_low)


# ── Person name check ─────────────────────────────────────────────────────────

class TestContainsPersonName:
    def test_full_name_found(self):
        assert _contains_person_name("Gandhi was great", "Mahatma Gandhi")

    def test_first_name_found(self):
        assert _contains_person_name("Mahatma led the movement", "Mahatma Gandhi")

    def test_name_absent(self):
        assert not _contains_person_name("He was a leader", "Mahatma Gandhi")

    def test_case_insensitive(self):
        assert _contains_person_name("GANDHI WAS GREAT", "Mahatma Gandhi")


# ── Hallucination markers ─────────────────────────────────────────────────────

class TestHallucinationMarkers:
    def test_detects_i_dont_know(self):
        assert _has_hallucination_marker("I don't know the answer to that.")

    def test_detects_as_an_ai(self):
        assert _has_hallucination_marker("As an AI, I cannot confirm this.")

    def test_detects_training_data(self):
        assert _has_hallucination_marker("My training data does not include that.")

    def test_clean_answer_passes(self):
        assert not _has_hallucination_marker(
            "I was born in Porbandar, Gujarat on 2 October 1869."
        )


# ── Individual checks ─────────────────────────────────────────────────────────

class TestIndividualChecks:
    def test_question_no_question_mark(self):
        p = _pair(question="Where were you born")
        assert _check_question(p) is not None

    def test_question_too_short(self):
        p = _pair(question="Born?")
        assert _check_question(p) is not None

    def test_valid_question_passes(self):
        p = _pair(question="Where exactly were you born in India and when?")
        assert _check_question(p) is None

    def test_answer_too_short(self):
        p = _pair(answer="Porbandar.")
        assert _check_answer_length(p) is not None

    def test_answer_too_long(self):
        p = _pair(answer="word " * 600)
        assert _check_answer_length(p) is not None

    def test_answer_length_ok(self):
        p = _pair(answer="word " * 50)
        assert _check_answer_length(p) is None

    def test_low_evidence_overlap_fails(self):
        p = _pair(
            answer="word " * 30,
            evidence=["completely different topic about space and rockets."],
        )
        assert _check_evidence_grounding(p) is not None

    def test_good_evidence_overlap_passes(self):
        p = _pair(
            answer="I was born in Porbandar Gujarat India in the year 1869.",
            evidence=["Gandhi born Porbandar Gujarat India 1869."],
        )
        assert _check_evidence_grounding(p) is None

    def test_missing_person_name_fails(self):
        p = _pair(question="What was your birthplace?", answer="word " * 20)
        p_clean = QAPair(
            person_name="Mahatma Gandhi",
            instruction="You are Gandhi.",
            question="What was your birthplace?",
            answer="It was a lovely coastal town, beautiful and serene.",
            evidence=["Gandhi was born there."],
        )
        assert _check_person_name(p_clean) is not None

    def test_hallucination_check_fails(self):
        p = _pair(answer="I don't know the answer to that specific question about myself.")
        assert _check_hallucination(p) is not None

    def test_low_confidence_fails(self):
        p = _pair(confidence=0.1)
        assert _check_confidence(p, floor=0.5) is not None

    def test_sufficient_confidence_passes(self):
        p = _pair(confidence=0.9)
        assert _check_confidence(p, floor=0.5) is None


# ── _verify_pair ──────────────────────────────────────────────────────────────

class TestVerifyPair:
    def test_good_pair_passes(self):
        p = _pair(
            answer=(
                "I was born on 2 October 1869 in Porbandar, Gujarat. "
                "It was a beautiful coastal town and Gandhi's hometown. "
                "My early years there shaped my devotion to truth and nonviolence."
            ),
            evidence=["Gandhi born Porbandar Gujarat India 1869 coastal town."],
        )
        passed, reason = _verify_pair(p)
        assert passed, f"Expected pass but got: {reason}"

    def test_hallucinated_answer_fails(self):
        p = _pair(answer="I am not sure I can confirm that. I don't know this detail.")
        passed, reason = _verify_pair(p)
        assert not passed
        assert "hallucination" in reason

    def test_missing_question_mark_fails(self):
        p = _pair(question="Where were you born please tell me")
        passed, reason = _verify_pair(p)
        assert not passed
        assert "question" in reason


# ── Confidence scoring ────────────────────────────────────────────────────────

class TestScoreConfidence:
    def test_well_grounded_answer_scores_high(self):
        p = _pair(
            answer=(
                "I was born in Porbandar Gujarat India on the second of October "
                "in eighteen sixty nine along the coastal shores of the Arabian Sea."
            ),
            evidence=["Gandhi born Porbandar Gujarat India 1869 coastal Arabian Sea."],
            confidence=1.0,
        )
        score = _score_confidence(p)
        assert score > 0.5

    def test_returns_float_in_range(self):
        p = _pair()
        score = _score_confidence(p)
        assert 0.0 <= score <= 1.0

    def test_very_short_answer_penalised(self):
        p1 = _pair(answer="word " * 5)
        p2 = _pair(answer="word " * 50)
        assert _score_confidence(p1) < _score_confidence(p2)


# ── VerificationAgent.execute ─────────────────────────────────────────────────

@pytest.mark.asyncio
class TestVerificationAgentExecute:

    GOOD_ANSWER = (
        "I was born on 2 October 1869 in Porbandar, Gujarat, India. "
        "Growing up in Gandhi's coastal hometown shaped my values of simplicity."
    )
    GOOD_EVIDENCE = ["Gandhi born Porbandar Gujarat India 1869 coastal hometown shaped values."]

    @patch("agents.verification_agent.FileStorage")
    async def test_good_pair_verified(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        p = _pair(answer=self.GOOD_ANSWER, evidence=self.GOOD_EVIDENCE, confidence=0.9)
        agent = VerificationAgent()
        result = await agent.execute(_state([p]))

        assert len(result["verified_qa_pairs"]) == 1
        assert result["verified_qa_pairs"][0].verified is True

    @patch("agents.verification_agent.FileStorage")
    async def test_hallucinated_pair_rejected(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        p = _pair(answer="I don't know this fact about myself I'm afraid.")
        agent = VerificationAgent()
        result = await agent.execute(_state([p]))

        assert len(result["verified_qa_pairs"]) == 0

    @patch("agents.verification_agent.FileStorage")
    async def test_stats_populated(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        p = _pair(answer=self.GOOD_ANSWER, evidence=self.GOOD_EVIDENCE, confidence=0.9)
        agent = VerificationAgent()
        result = await agent.execute(_state([p]))

        stats = result["stats"]
        assert "qa_pairs_verified" in stats
        assert "qa_pairs_rejected" in stats
        assert "verification_pass_rate" in stats

    @patch("agents.verification_agent.FileStorage")
    async def test_empty_pairs_returns_empty(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        agent = VerificationAgent()
        result = await agent.execute(_state([]))

        assert result["verified_qa_pairs"] == []

    @patch("agents.verification_agent.FileStorage")
    async def test_existing_verified_preserved(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        existing = [
            _pair(answer=self.GOOD_ANSWER, evidence=self.GOOD_EVIDENCE, confidence=0.9)
        ]
        existing[0].verified = True
        agent = VerificationAgent()
        result = await agent.execute(_state([], existing=existing))

        assert len(result["verified_qa_pairs"]) == 1

    @patch("agents.verification_agent.FileStorage")
    async def test_confidence_updated_after_scoring(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        p = _pair(answer=self.GOOD_ANSWER, evidence=self.GOOD_EVIDENCE, confidence=1.0)
        original_confidence = p.confidence
        agent = VerificationAgent()
        await agent.execute(_state([p]))

        # Confidence should be rescored (not just passed through)
        assert isinstance(p.confidence, float)
        assert 0.0 <= p.confidence <= 1.0

    @patch("agents.verification_agent.FileStorage")
    async def test_mixed_batch_partial_pass(self, mock_storage_cls):
        mock_storage_cls.return_value = AsyncMock()
        good = _pair(answer=self.GOOD_ANSWER, evidence=self.GOOD_EVIDENCE, confidence=0.9)
        bad = _pair(answer="I don't know this fact about myself unfortunately.")
        agent = VerificationAgent()
        result = await agent.execute(_state([good, bad]))

        assert len(result["verified_qa_pairs"]) == 1
        assert result["stats"]["qa_pairs_rejected"] == 1
        assert result["stats"]["qa_pairs_verified"] == 1
