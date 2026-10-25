"""Hybrid retrieval: BM25 + pgvector, reciprocal rank fusion, cross-encoder rerank.

Pipeline for a question:
  1. direct lookup: refs written in the question ("COBS 4.2.1") are resolved and ranked
     first; section/chapter refs ("SYSC 6.1") promote candidates from that section
  2. candidates: BM25 and vector search over chunks, each collapsed to provisions
  3. fusion: RRF over the two provision rankings
  4. rerank: cross-encoder over the top `rerank_depth` fused provisions
  5. expansion: one level of cross-references from the top-k hits (returned separately)
"""

import re
import time
from dataclasses import dataclass, field
from typing import Literal

import bm25s
import Stemmer

from fca_rag import settings
from fca_rag.db import connect
from fca_rag.retrieval import models
from fca_rag.retrieval.fusion import collapse, rrf
from fca_rag.retrieval.lookup import RefMention, find_mentions

Mode = Literal["vector", "bm25", "hybrid", "hybrid_rerank"]
MODES: tuple[Mode, ...] = ("vector", "bm25", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    ref: str
    score: float
    via: str  # "direct" | "section" | "search" | "xref:<parent ref>"
    text: str = ""
    type: str = ""
    chapter_title: str = ""
    section_title: str = ""
    url: str = ""


@dataclass
class RetrievalResult:
    question: str
    mode: Mode
    hits: list[Hit]  # ranked; this is what retrieval metrics score
    expanded: list[Hit] = field(default_factory=list)  # cross-referenced provisions
    mentions: list[RefMention] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def refs(self) -> list[str]:
        return [h.ref for h in self.hits]


def _tokenize_ref_aware(texts: list[str]) -> list[str]:
    # Keep refs like "6.1.1R" as tokens by protecting dots inside numbers.
    return [re.sub(r"(?<=\d)\.(?=\d|-)", "_", t) for t in texts]


class Retriever:
    def __init__(
        self,
        candidate_depth: int = 50,
        rerank_depth: int = 30,
        rerank_strategy: Literal["replace", "fuse"] | None = None,
        rerank_model: str | None = None,
    ):
        self.candidate_depth = candidate_depth
        self.rerank_depth = rerank_depth
        # "replace": order the head by cross-encoder score alone.
        # "fuse": RRF of the cross-encoder order with the hybrid order.
        self.rerank_strategy = rerank_strategy or settings.rerank_strategy()
        self.rerank_model = rerank_model
        self.conn = connect()
        rows = self.conn.execute("SELECT id, ref, embed_text FROM chunks ORDER BY id").fetchall()
        self.chunk_refs = [r["ref"] for r in rows]
        self.chunks_by_ref: dict[str, list[str]] = {}  # all chunk texts per provision, for reranking
        for r in rows:
            self.chunks_by_ref.setdefault(r["ref"], []).append(r["embed_text"])
        self.stemmer = Stemmer.Stemmer("english")
        self.bm25 = bm25s.BM25()
        corpus = bm25s.tokenize(_tokenize_ref_aware([r["embed_text"] for r in rows]),
                                stopwords="en", stemmer=self.stemmer, show_progress=False)
        self.bm25.index(corpus, show_progress=False)
        prov = self.conn.execute("SELECT ref, number, sourcebook, section, chapter FROM provisions").fetchall()
        self.known = {f"{p['sourcebook']} {p['number']}".upper(): p["ref"] for p in prov}
        self.section_of = {p["ref"]: (f"{p['sourcebook']} {p['section']}", f"{p['sourcebook']} {p['chapter']}") for p in prov}

    # -- candidate generators (provision-level rankings) --------------------------------
    def bm25_search(self, question: str, depth: int) -> list[str]:
        q = bm25s.tokenize(_tokenize_ref_aware([question]), stopwords="en", stemmer=self.stemmer, show_progress=False)
        idx, _ = self.bm25.retrieve(q, k=min(depth * 3, len(self.chunk_refs)), show_progress=False)
        return collapse([self.chunk_refs[i] for i in idx[0]])[:depth]

    def vector_search(self, question: str, depth: int) -> list[str]:
        vec = models.embed_query(question)
        rows = self.conn.execute(
            "SELECT ref FROM chunks ORDER BY embedding <=> %s LIMIT %s", (vec, depth * 3)
        ).fetchall()
        return collapse([r["ref"] for r in rows])[:depth]

    # -- main entry point -----------------------------------------------------------------
    def warmup(self) -> None:
        """Load models so the first timed query does not pay for it."""
        models.embed_query("warmup")
        models.rerank_scores("warmup", ["warmup"], self.rerank_model)

    def search(
        self, question: str, mode: Mode = "hybrid_rerank", k: int = 5, expand: bool = True, lookup: bool = True
    ) -> RetrievalResult:
        timings: dict[str, float] = {}
        t = time.perf_counter()

        def lap(name: str) -> None:
            nonlocal t
            now = time.perf_counter()
            timings[name] = round((now - t) * 1000, 1)
            t = now

        mentions = find_mentions(question, self.known) if lookup else []
        direct = [m.ref for m in mentions if m.level == "provision" and m.resolved]
        scopes = {m.ref for m in mentions if m.level in ("section", "chapter")}
        lap("lookup")

        if mode == "bm25":
            ranked = [(r, 1.0 / (i + 1)) for i, r in enumerate(self.bm25_search(question, self.candidate_depth))]
            lap("bm25")
        elif mode == "vector":
            ranked = [(r, 1.0 / (i + 1)) for i, r in enumerate(self.vector_search(question, self.candidate_depth))]
            lap("vector")
        else:
            b = self.bm25_search(question, self.candidate_depth)
            lap("bm25")
            v = self.vector_search(question, self.candidate_depth)
            lap("vector")
            ranked = rrf([b, v])
            lap("fusion")
            if mode == "hybrid_rerank":
                head = [r for r, _ in ranked[: self.rerank_depth]]
                # Score every chunk of each candidate and keep the provision's best chunk, so a
                # long provision is judged on its most relevant part, not just its opening.
                pairs = [(r, text) for r in head for text in self.chunks_by_ref[r]]
                chunk_scores = models.rerank_scores(question, [t for _, t in pairs], self.rerank_model)
                best: dict[str, float] = {}
                for (r, _), sc in zip(pairs, chunk_scores):
                    best[r] = max(best.get(r, float("-inf")), sc)
                reranked = sorted(best.items(), key=lambda x: -x[1])
                if self.rerank_strategy == "fuse":
                    reranked = rrf([head, [r for r, _ in reranked]])
                ranked = reranked + ranked[self.rerank_depth :]
                lap("rerank")

        # Direct refs first, then candidates inside a mentioned section/chapter, then the rest.
        order: list[tuple[str, float, str]] = [(r, 1e9, "direct") for r in direct]
        in_scope = [(r, s, "section") for r, s in ranked if scopes & set(self.section_of.get(r, ()))]
        rest = [(r, s, "search") for r, s in ranked if not scopes & set(self.section_of.get(r, ()))]
        seen: set[str] = set()
        hits: list[Hit] = []
        for r, s, via in order + in_scope + rest:
            if r not in seen:
                seen.add(r)
                hits.append(Hit(r, float(s), via))
            if len(hits) == k:
                break
        self._fill(hits)

        expanded: list[Hit] = []
        if expand:
            for h in hits:
                for ref in h_cross_refs(self.conn, h.ref):
                    if ref not in seen and ref in self.section_of:
                        seen.add(ref)
                        expanded.append(Hit(ref, 0.0, f"xref:{h.ref}"))
            self._fill(expanded)
        lap("fetch")
        timings["total"] = round(sum(timings.values()), 1)
        return RetrievalResult(question, mode, hits, expanded, mentions, timings)

    def _fill(self, hits: list[Hit]) -> None:
        if not hits:
            return
        rows = self.conn.execute(
            "SELECT ref, text, type, chapter_title, section_title, url FROM provisions WHERE ref = ANY(%s)",
            ([h.ref for h in hits],),
        ).fetchall()
        by = {r["ref"]: r for r in rows}
        for h in hits:
            r = by.get(h.ref)
            if r:
                h.text, h.type, h.url = r["text"], r["type"], r["url"]
                h.chapter_title, h.section_title = r["chapter_title"], r["section_title"]


def h_cross_refs(conn, ref: str) -> list[str]:
    row = conn.execute("SELECT cross_refs FROM provisions WHERE ref = %s", (ref,)).fetchone()
    return list(row["cross_refs"]) if row else []
