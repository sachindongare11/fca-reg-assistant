"""Rank aggregation helpers."""

RRF_K = 60


def collapse(refs: list[str]) -> list[str]:
    """Chunk-level ranking -> provision-level ranking (each provision at its best rank)."""
    return list(dict.fromkeys(refs))


def rrf(rankings: list[list[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: score(d) = sum over lists of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, ref in enumerate(ranking, start=1):
            scores[ref] = scores.get(ref, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
