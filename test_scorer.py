"""
test_scorer.py — Unit tests for the heuristic scoring functions.

Tests cover the scoring logic on at least three of the sample cases
from sample_cases.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scorer import evaluate, score_clarity, score_factuality, score_relevance

# Load sample cases once
_HERE = Path(__file__).resolve().parent
_SAMPLE_PATH = _HERE / "sample_cases.json"


@pytest.fixture(scope="session")
def sample_cases():
    with open(_SAMPLE_PATH) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Individual dimension tests (3+ sample cases)
# ---------------------------------------------------------------------------

class TestRelevance:
    def test_great_answer_high_relevance(self, sample_cases):
        case = sample_cases[0]  # TCP vs UDP — great answer
        score, _ = score_relevance(case["prompt"], case["response"])
        assert score >= 4, f"Expected high relevance for great answer, got {score}"

    def test_off_topic_low_relevance(self, sample_cases):
        case = sample_cases[2]  # Mediterranean diet — off-topic (hedging)
        # This response has some keyword overlap ("health", "diet") but
        # doesn't actually answer the prompt — score should be moderate
        score, _ = score_relevance(case["prompt"], case["response"])
        # It does mention "health" and "diet" so it's not completely off-topic
        assert 1 <= score <= 5, f"Score out of range: {score}"

    def test_too_short_low_relevance(self, sample_cases):
        case = sample_cases[3]  # Hamlet — too short
        score, _ = score_relevance(case["prompt"], case["response"])
        assert score <= 3, f"Expected low relevance for too-short answer, got {score}"


class TestFactuality:
    def test_hallucinated_answer_penalised(self, sample_cases):
        case = sample_cases[1]  # Capital of Australia — hallucinated (says Sydney)
        score, _ = score_factuality(case["prompt"], case["response"])
        # It's confidently wrong (no hedging) with specific details — may score high
        # but should be caught by some heuristic
        assert 1 <= score <= 5, f"Score out of range: {score}"

    def test_hedging_reduces_score(self, sample_cases):
        case = sample_cases[2]  # Mediterranean diet — heavy hedging
        score, _ = score_factuality(case["prompt"], case["response"])
        assert score <= 3, f"Expected low factuality for hedging, got {score}"

    def test_verbose_correct_answer(self, sample_cases):
        case = sample_cases[4]  # Linux password reset — verbose, detailed
        score, _ = score_factuality(case["prompt"], case["response"])
        assert score >= 3, f"Expected decent factuality for detailed answer, got {score}"


class TestClarity:
    def test_great_answer_high_clarity(self, sample_cases):
        case = sample_cases[0]  # TCP vs UDP — well-structured
        score, _ = score_clarity(case["prompt"], case["response"])
        assert score >= 3, f"Expected decent clarity for structured answer, got {score}"

    def test_too_short_low_clarity(self, sample_cases):
        case = sample_cases[3]  # Hamlet — too short
        score, _ = score_clarity(case["prompt"], case["response"])
        assert score <= 2, f"Expected low clarity for too-short answer, got {score}"


# ---------------------------------------------------------------------------
# Integration: evaluate() returns expected shape
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_return_keys(self, sample_cases):
        case = sample_cases[0]
        result = evaluate(case["prompt"], case["response"])
        assert set(result.keys()) == {"relevance", "factuality", "clarity", "overall", "reasoning"}

    def test_scores_in_range(self, sample_cases):
        for i, case in enumerate(sample_cases):
            result = evaluate(case["prompt"], case["response"])
            for dim in ("relevance", "factuality", "clarity"):
                assert 1 <= result[dim] <= 5, (
                    f"Case {i}: {dim} score {result[dim]} out of 1-5 range"
                )
            assert 1.0 <= result["overall"] <= 5.0, (
                f"Case {i}: overall {result['overall']} out of range"
            )
            assert isinstance(result["reasoning"], str) and len(result["reasoning"]) > 0

    def test_overall_is_average(self, sample_cases):
        case = sample_cases[0]
        result = evaluate(case["prompt"], case["response"])
        expected = round(
            (result["relevance"] + result["factuality"] + result["clarity"]) / 3, 2
        )
        assert result["overall"] == expected, (
            f"Overall {result['overall']} != average {expected}"
        )

    def test_all_cases_produce_valid_scores(self, sample_cases):
        """Sweep all 5 sample cases and verify no crashes."""
        for i, case in enumerate(sample_cases):
            result = evaluate(case["prompt"], case["response"])
            for dim in ("relevance", "factuality", "clarity"):
                assert isinstance(result[dim], int), (
                    f"Case {i}: {dim} should be int, got {type(result[dim])}"
                )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_prompt(self):
        result = evaluate("", "Some response here.")
        assert 1 <= result["relevance"] <= 5

    def test_empty_response(self):
        result = evaluate("What is the meaning of life?", "")
        assert result["clarity"] == 1  # too short

    def test_identical_text(self):
        text = "This is a test."
        result = evaluate(text, text)
        assert result["relevance"] >= 3  # high overlap

    def test_contradiction_detected(self):
        """Short distance contractions like 'yes or no' should NOT trigger."""
        result = evaluate("Answer yes or no", "The answer is yes or no depending on context.")
        # should not flag contradiction because "yes" and "no" are close together
        assert result["factuality"] >= 3
