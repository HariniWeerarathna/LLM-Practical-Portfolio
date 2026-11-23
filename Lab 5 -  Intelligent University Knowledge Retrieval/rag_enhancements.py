from typing import Sequence


def detect_query_language(query: str) -> str | None:
    """Detect Sinhala or Tamil script so only those queries need translation."""
    sinhala_count = sum("\u0d80" <= char <= "\u0dff" for char in query)
    tamil_count = sum("\u0b80" <= char <= "\u0bff" for char in query)

    if sinhala_count == 0 and tamil_count == 0:
        return None
    return "Sinhala" if sinhala_count >= tamil_count else "Tamil"


def retrieval_confidence(scores: Sequence[float]) -> float | None:
    """Return the top cross-encoder relevance score for the retry heuristic."""
    if len(scores) == 0:
        return None

    return max(0.0, min(1.0, max(float(value) for value in scores)))


def should_retry_retrieval(
    candidate_count: int,
    confidence: float | None,
    threshold: float = 0.5,
) -> bool:
    if candidate_count == 0:
        return True
    return confidence is not None and confidence < threshold
