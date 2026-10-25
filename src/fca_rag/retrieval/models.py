"""Local embedding and reranking models (sentence-transformers), loaded lazily once."""

from functools import lru_cache

from fca_rag import settings

# BGE retrieval models expect this instruction on queries (not on passages).
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _device() -> str:
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache
def embedder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embed_model(), device=_device())


@lru_cache
def reranker(name: str | None = None):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name or settings.rerank_model(), device=_device(), max_length=512)


def embed_passages(texts: list[str], batch_size: int = 64):
    return embedder().encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=len(texts) > 500)


def embed_query(text: str):
    prefix = BGE_QUERY_PREFIX if "bge" in settings.embed_model().lower() else ""
    return embedder().encode(prefix + text, normalize_embeddings=True)


def embedding_dim() -> int:
    m = embedder()
    get_dim = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
    return get_dim()


def rerank_scores(query: str, passages: list[str], model: str | None = None) -> list[float]:
    if not passages:
        return []
    return [float(s) for s in reranker(model).predict([(query, p) for p in passages], batch_size=32)]
