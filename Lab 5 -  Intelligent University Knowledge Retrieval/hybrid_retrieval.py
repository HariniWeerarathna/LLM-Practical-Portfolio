import re
from collections import Counter
from math import log
from typing import Callable, Hashable, Sequence, TypeVar


T = TypeVar("T")


class BM25Index:
    """Small in-memory BM25 index for the application's Chroma chunks."""

    def __init__(
        self,
        documents: Sequence[str],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.k1 = k1
        self.b = b
        self._tokens = [
            re.findall(r"\w+", document.casefold()) for document in documents
        ]
        self._term_frequencies = [Counter(tokens) for tokens in self._tokens]
        self._document_lengths = [len(tokens) for tokens in self._tokens]
        self._average_document_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths
            else 0.0
        )

        document_frequencies = Counter(
            term
            for frequencies in self._term_frequencies
            for term in frequencies
        )
        document_count = len(self._tokens)
        self._inverse_document_frequencies = {
            term: log(
                1 + (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for term, frequency in document_frequencies.items()
        }

    def rank(self, query: str, limit: int = 8) -> list[int]:
        """Return matching document indexes in descending BM25 score order."""
        query_terms = re.findall(r"\w+", query.casefold())
        if not query_terms or limit <= 0 or not self._tokens:
            return []

        average_length = self._average_document_length or 1.0
        scores = [0.0] * len(self._tokens)

        for index, frequencies in enumerate(self._term_frequencies):
            length_normalization = self.b * (
                self._document_lengths[index] / average_length
            )
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + length_normalization
                )
                scores[index] += self._inverse_document_frequencies[term] * (
                    frequency * (self.k1 + 1) / denominator
                )

        ranked_indexes = sorted(
            (index for index, score in enumerate(scores) if score > 0),
            key=lambda index: (-scores[index], index),
        )
        return ranked_indexes[:limit]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[T]],
    key: Callable[[T], Hashable],
    constant: int = 60,
) -> list[T]:
    """Combine ranked result lists with reciprocal rank fusion."""
    items: dict[Hashable, T] = {}
    scores: Counter[Hashable] = Counter()

    for ranking in rankings:
        seen_in_ranking: set[Hashable] = set()
        for rank, item in enumerate(ranking, start=1):
            item_key = key(item)
            if item_key in seen_in_ranking:
                continue
            seen_in_ranking.add(item_key)
            items.setdefault(item_key, item)
            scores[item_key] += 1.0 / (constant + rank)

    ordered_keys = sorted(
        items,
        key=lambda item_key: (-scores[item_key], str(item_key)),
    )
    return [items[item_key] for item_key in ordered_keys]


def retrieval_metrics(
    retrieved_documents: Sequence[str],
    relevant_documents: Sequence[str],
    k: int = 5,
) -> tuple[float | None, float | None]:
    """Calculate document-level Recall@k and reciprocal rank."""

    def normalize(filename: str) -> str:
        return filename.strip().replace("\\", "/").rsplit("/", 1)[-1].casefold()

    relevant = {normalize(filename) for filename in relevant_documents if filename.strip()}
    if not relevant:
        return None, None

    ranked = [normalize(filename) for filename in retrieved_documents[:k]]
    hits = [rank for rank, filename in enumerate(ranked, start=1) if filename in relevant]
    recall = len({ranked[rank - 1] for rank in hits} & relevant) / len(relevant)
    mrr = 1.0 / hits[0] if hits else 0.0
    return recall, mrr
