"""
scorer.py — Rubric-based heuristic scoring for LLM prompt/response pairs.

Each score (relevance, factuality, clarity) is 1–5. The overall is their average.
A short reasoning string is generated explaining the scores.

No external API or model is required — all heuristics are computed locally.
"""

from __future__ import annotations

import re
import string
from typing import Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _normalise(text: str) -> str:
    """Lower-case and strip punctuation for keyword matching."""
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text


def _tokenise(text: str) -> set[str]:
    return set(_normalise(text).split())


def _keyword_overlap(prompt: str, response: str) -> float:
    """Fraction of prompt content-words that appear in the response (recall)."""
    p_tokens = _tokenise(prompt)
    r_tokens = _tokenise(response)
    # Exclude very common stopwords so overlap measures real content words
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "can", "shall", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "and", "or", "but", "if",
        "because", "so", "than", "that", "this", "these", "those", "it",
        "its", "you", "your", "i", "my", "me", "we", "our", "they", "them",
        "not", "no", "nor", "just", "about", "up", "out", "also", "very",
        "what", "which", "who", "whom", "how", "when", "where", "why",
    }
    p_content = p_tokens - stopwords
    r_content = r_tokens - stopwords

    if not p_content:
        return 0.0

    intersection = p_content & r_content
    return len(intersection) / len(p_content)


def _sentence_count(text: str) -> int:
    """Rough sentence count based on sentence-ending punctuation."""
    return max(1, len(re.findall(r"[.!?]+", text)))


def _hedging_phrases(text: str) -> list[str]:
    """Detect hedging / uncertainty language."""
    patterns = [
        r"\bi\s+think\b",
        r"\bmaybe\b",
        r"\bperhaps\b",
        r"\bmight\b",
        r"\bpossibly\b",
        r"\bi\s+believe\b",
        r"\bin\s+my\s+opinion\b",
        r"\bi\s+guess\b",
        r"\bnot\s+sure\b",
        r"\bcould\s+be\b",
        r"\bkind\s+of\b",
        r"\bsort\s+of\b",
        r"\bprobably\b",
        r"\bit\s+seems\b",
    ]
    matches = []
    for pat in patterns:
        matches.extend(re.findall(pat, text.lower()))
    return matches


def _contains_contradiction(text: str) -> bool:
    """Crude check for contradictory phrase pairs in the same response."""
    text_lower = text.lower()
    contradictions = [
        (r"\byes\b", r"\bno\b"),
        (r"\balways\b", r"\bnever\b"),
        (r"\bincrease\b", r"\bdecrease\b"),
        (r"\bpositive\b", r"\bnegative\b"),
        (r"\btrue\b", r"\bfalse\b"),
    ]
    for a, b in contradictions:
        if re.search(a, text_lower) and re.search(b, text_lower):
            # Ensure both aren't part of a single phrase like "yes or no"
            if abs(text_lower.find(re.search(a, text_lower).group()) -
                    text_lower.find(re.search(b, text_lower).group())) > 20:
                return True
    return False


def _has_numbers(text: str) -> bool:
    """Check if the response contains specific numbers/statistics."""
    return bool(re.search(r"\b\d+([.,]\d+)?", text))


def _has_citation(text: str) -> bool:
    """Check for citation-like patterns."""
    return bool(re.search(r"\[\d+\]|\(https?://|\(source", text.lower()))


def _word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# Dimension scorers
# ---------------------------------------------------------------------------

def score_relevance(prompt: str, response: str) -> tuple[int, str]:
    """How well the response addresses the prompt."""
    overlap = _keyword_overlap(prompt, response)

    # Check if the prompt asks a question and response provides an answer
    prompt_has_question = "?" in prompt
    response_has_answer = any(
        phrase in response.lower() for phrase in [
            "yes", "no", "the answer", "in short", "to answer",
            "here", "this means", "specifically",
        ]
    )

    if overlap > 0.5:
        score = 5
        detail = "Strong keyword coverage; response directly addresses the prompt."
    elif overlap > 0.3:
        score = 4
        detail = "Good keyword coverage with minor gaps."
    elif overlap > 0.15:
        score = 3
        detail = "Moderate keyword overlap — partially addresses the prompt."
    elif overlap > 0.05:
        score = 2
        detail = "Low keyword overlap — response may be off-topic."
    else:
        score = 1
        detail = "Negligible keyword overlap — response is off-topic."

    # Bonus for question-answering
    if prompt_has_question and response_has_answer and score < 5:
        score = min(5, score + 1)
        detail += " Provides direct answer to the question."

    # Penalty if the response is extremely short
    if _word_count(response) < 5 and score > 1:
        score = max(1, score - 1)
        detail += " Response is too brief to be substantive."

    return score, detail


def score_factuality(prompt: str, response: str) -> tuple[int, str]:
    """How factual / confident the response appears (heuristic)."""
    hedging = _hedging_phrases(response)
    wc = _word_count(response)
    contradictions = _contains_contradiction(response)
    has_numbers = _has_numbers(response)
    has_citations = _has_citation(response)

    # Too short to judge
    if wc < 5:
        return 2, "Response is too short to assess factuality."

    score = 4  # start neutral

    if contradictions:
        score -= 2
        detail = "Contains contradictory statements."
    elif len(hedging) >= 3:
        score -= 2
        detail = "Heavy hedging language suggests uncertainty."
    elif len(hedging) >= 1:
        score -= 1
        detail = "Some hedging language detected."
    else:
        detail = "No hedging detected — appears confident."

    # Bonus for specific details
    if has_numbers:
        score = min(5, score + 1)
        detail += " Includes specific numbers/statistics."
    if has_citations:
        score = min(5, score + 1)
        detail += " Includes citations or references."

    # Short responses that aren't hedging can still be factual but lack depth
    if wc < 20 and not contradictions and len(hedging) == 0 and not has_numbers:
        if score > 3:
            score = 3
            detail = "Short response without supporting detail — plausible but unverifiable."

    score = max(1, min(5, score))
    return score, detail


def score_clarity(prompt: str, response: str) -> tuple[int, str]:
    """How clear and well-structured the response is."""
    wc = _word_count(response)
    sentences = _sentence_count(response)
    avg_sentence_length = wc / sentences if sentences > 0 else wc

    # Very short → unclear by definition
    if wc < 5:
        return 1, "Response is far too short to be clear."

    if wc < 15:
        return 2, "Response is too brief for a thorough explanation."

    score = 3

    # Check structure signals
    has_paragraphs = "\n\n" in response.strip()
    has_bullets = bool(re.search(r"^[\s]*[-*+]\s", response, re.MULTILINE))
    has_numbers_list = bool(re.search(r"^\s*\d+\.\s", response, re.MULTILINE))

    # Sentence length sweet spot
    if 12 <= avg_sentence_length <= 25:
        score += 1
        detail = "Well-structured sentences."
    elif avg_sentence_length > 35:
        score -= 1
        detail = "Sentences are overly long."
    elif avg_sentence_length < 8:
        score -= 1
        detail = "Sentences are very short / choppy."
    else:
        detail = "Adequate sentence structure."

    if has_paragraphs:
        score += 1
        detail += " Uses paragraph breaks for readability."
    if has_bullets or has_numbers_list:
        score += 1
        detail += " Uses lists/structuring for clarity."

    # Caps-lock / excessive punctuation penalty
    upper_ratio = sum(1 for c in response if c.isupper()) / max(1, len(response))
    if upper_ratio > 0.6:
        score -= 1
        detail += " Excessive capitalization reduces readability."

    score = max(1, min(5, score))
    return score, detail


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

ScoreDict = dict[str, Any]
"""Schema: {"relevance": int, "factuality": int, "clarity": int,
            "overall": float, "reasoning": str}"""


def evaluate(prompt: str, response: str) -> ScoreDict:
    """Score a single prompt/response pair.

    Returns a dict with keys: relevance, factuality, clarity, overall, reasoning.
    """
    rel_score, rel_reason = score_relevance(prompt, response)
    fac_score, fac_reason = score_factuality(prompt, response)
    cla_score, cla_reason = score_clarity(prompt, response)

    overall = round((rel_score + fac_score + cla_score) / 3, 2)

    reasoning_parts = [
        f"Relevance ({rel_score}/5): {rel_reason}",
        f"Factuality ({fac_score}/5): {fac_reason}",
        f"Clarity ({cla_score}/5): {cla_reason}",
    ]

    return {
        "relevance": rel_score,
        "factuality": fac_score,
        "clarity": cla_score,
        "overall": overall,
        "reasoning": " | ".join(reasoning_parts),
    }


def batch_evaluate(
    cases: list[dict[str, str | None]],
) -> dict[str, Any]:
    """Score multiple cases and return results with summary statistics.

    Each case dict must have at least 'prompt' and 'response'.
    An optional 'expected_topic' field is passed through in the output.
    """
    results = []
    all_overalls: list[float] = []

    for case in cases:
        prompt = case.get("prompt", "")
        response = case.get("response", "")
        expected_topic = case.get("expected_topic")

        score = evaluate(prompt, response)

        entry: dict[str, Any] = {
            "prompt": prompt,
            "response": response,
            "scores": score,
        }
        if expected_topic:
            entry["expected_topic"] = expected_topic

        results.append(entry)
        all_overalls.append(score["overall"])

    if all_overalls:
        avg = round(sum(all_overalls) / len(all_overalls), 2)
        avg_relevance = round(
            sum(r["scores"]["relevance"] for r in results) / len(results), 2
        )
        avg_factuality = round(
            sum(r["scores"]["factuality"] for r in results) / len(results), 2
        )
        avg_clarity = round(
            sum(r["scores"]["clarity"] for r in results) / len(results), 2
        )
    else:
        avg = avg_relevance = avg_factuality = avg_clarity = 0.0

    return {
        "results": results,
        "summary": {
            "total_cases": len(cases),
            "average_scores": {
                "relevance": avg_relevance,
                "factuality": avg_factuality,
                "clarity": avg_clarity,
                "overall": avg,
            },
        },
    }
