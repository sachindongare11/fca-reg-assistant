"""Question -> cited, checked answer.

  1. retrieve (hybrid + rerank, direct lookup, one level of cross-ref expansion)
  2. generate with prompts/answer_v*.md
  3. structural citation check: every citation must be in the retrieved context, and
     every factual sentence must carry one
  4. LLM judge (prompts/judge_support_v*.md): does the cited text support the sentence?
  5. keep supported/partial sentences; strip the rest (kept in the result as flagged);
     if nothing survives, refuse
"""

import json
import time
from dataclasses import asdict, dataclass, field

from fca_rag import prompts
from fca_rag.config import LOADED_SOURCEBOOKS
from fca_rag.generate.citations import Sentence, check_citations, is_not_covered, rebuild, split_sentences
from fca_rag.generate.context import build_context, provision_block
from fca_rag.llm import LLM, LLMRefusal, LLMResponse, get_llm
from fca_rag.retrieval.retriever import Hit, Mode, RetrievalResult, Retriever

NOT_COVERED_MESSAGE = (
    f"The Handbook sections loaded ({', '.join(LOADED_SOURCEBOOKS)}) do not cover this question."
)
UNSUPPORTED_MESSAGE = (
    "No statement in the draft answer could be verified against the cited Handbook provisions, "
    "so no answer is given."
)


@dataclass
class AnswerResult:
    question: str
    answer: str  # final, checked text shown to the user
    refused: bool
    refusal_reason: str  # "" | "not_covered" | "all_unsupported" | "provider_refusal"
    draft: str  # raw model output
    sentences: list[Sentence]
    retrieved: list[str]  # ranked refs
    expanded: list[str]  # cross-referenced refs included in context
    context_refs: list[str]
    sources: list[dict]  # provisions shown in the UI: ref, type, titles, url, text
    llm_calls: list[dict] = field(default_factory=list)
    prompt_versions: dict[str, str] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def cost_usd(self) -> float | None:
        costs = [c.get("cost_usd") for c in self.llm_calls]
        return None if any(c is None for c in costs) else round(sum(costs), 6)

    @property
    def flagged(self) -> list[Sentence]:
        return [s for s in self.sentences if not s.kept]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["cost_usd"] = self.cost_usd
        return d


class Answerer:
    def __init__(self, retriever: Retriever | None = None, llm: LLM | None = None, judge: LLM | None = None,
                 k: int = 5, judge_enabled: bool = True):
        self.retriever = retriever or Retriever()
        self.llm = llm or get_llm("answer")
        self.judge = judge or (get_llm("judge") if judge_enabled else None)
        self.k = k
        self.answer_prompt = prompts.load("answer")
        self.judge_prompt = prompts.load("judge_support")

    def retrieve(self, question: str, mode: Mode = "hybrid_rerank") -> RetrievalResult:
        return self.retriever.search(question, mode=mode, k=self.k, expand=True)

    def answer(self, question: str, mode: Mode = "hybrid_rerank", retrieval: RetrievalResult | None = None) -> AnswerResult:
        """Full pipeline. Pass `retrieval` to reuse a precomputed result (e.g. from a batch
        run where retrieval is sequential and generation is parallel)."""
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        ret = retrieval or self.retrieve(question, mode)
        timings["retrieval"] = ret.timings_ms.get("total", round((time.perf_counter() - t0) * 1000, 1))
        context, included = build_context(ret.hits, ret.expanded)
        by_ref = {h.ref: h for h in included}
        result = AnswerResult(
            question=question, answer="", refused=False, refusal_reason="", draft="", sentences=[],
            retrieved=ret.refs, expanded=[h.ref for h in included[len(ret.hits):]],
            context_refs=list(by_ref), sources=[_source(h) for h in included],
            prompt_versions={"answer": self.answer_prompt.id},
        )

        t1 = time.perf_counter()
        try:
            resp = self.llm.complete(self.answer_prompt.system,
                                     self.answer_prompt.render_user(question=question, context=context))
        except LLMRefusal as e:
            result.refused, result.refusal_reason, result.answer = True, "provider_refusal", str(e)
            result.timings_ms = {**timings, "total": _total(timings, t0, retrieval is not None)}
            return result
        timings["generation"] = round((time.perf_counter() - t1) * 1000, 1)
        result.llm_calls.append(_call("answer", resp))
        result.draft = resp.text.strip()
        self._finalize(result, by_ref, timings)
        result.timings_ms = {**timings, "total": _total(timings, t0, retrieval is not None)}
        return result

    def answer_from_draft(self, question: str, draft: str, retrieval: RetrievalResult) -> AnswerResult:
        """Run only the post-generation checks on an existing draft (used to re-score an
        eval run after changing the checks, without paying for new generations)."""
        _, included = build_context(retrieval.hits, retrieval.expanded)
        by_ref = {h.ref: h for h in included}
        result = AnswerResult(
            question=question, answer="", refused=False, refusal_reason="", draft=draft.strip(), sentences=[],
            retrieved=retrieval.refs, expanded=[h.ref for h in included[len(retrieval.hits):]],
            context_refs=list(by_ref), sources=[_source(h) for h in included],
            prompt_versions={"answer": self.answer_prompt.id},
        )
        timings: dict[str, float] = {}
        self._finalize(result, by_ref, timings)
        result.timings_ms = timings
        return result

    def _finalize(self, result: AnswerResult, by_ref: dict[str, Hit], timings: dict[str, float]) -> None:
        """Refusal detection, citation checks, support judge, stripping."""
        question = result.question
        if is_not_covered(result.draft):
            result.refused, result.refusal_reason, result.answer = True, "not_covered", NOT_COVERED_MESSAGE
            return

        sentences = check_citations(split_sentences(result.draft), set(by_ref))
        to_judge = [s for s in sentences if s.status == "cited"]
        if to_judge and self.judge is not None:
            t2 = time.perf_counter()
            result.prompt_versions["judge"] = self.judge_prompt.id
            self._judge(question, to_judge, by_ref, result)
            timings["judge"] = round((time.perf_counter() - t2) * 1000, 1)
        elif self.judge is None:
            for s in to_judge:  # judge disabled: structural check only
                s.verdict, s.reason = "supported", "judge disabled"

        result.sentences = sentences
        result.answer = rebuild(sentences)
        if not any(s.kept and s.status == "cited" for s in sentences):
            result.refused, result.refusal_reason, result.answer = True, "all_unsupported", UNSUPPORTED_MESSAGE

    def _judge(self, question: str, sentences: list[Sentence], by_ref: dict[str, Hit], result: AnswerResult) -> None:
        cited = list(dict.fromkeys(r for s in sentences for r in s.citations))
        sentence_lines = "\n".join(
            f"[{s.id}] {s.text}  (cites: {', '.join(s.citations)})"
            + (f'\n     this is a list item continuing: "{s.context}"' if s.context else "")
            for s in sentences
        )
        provisions = "\n\n".join(provision_block(by_ref[r], 8000) for r in cited)
        user = self.judge_prompt.render_user(question=question, sentences=sentence_lines, provisions=provisions)
        try:
            resp = self.judge.complete(self.judge_prompt.system, user, json_mode=True)
        except LLMRefusal as e:
            for s in sentences:
                s.verdict, s.reason = "unsupported", f"judge refused: {e}"
            return
        result.llm_calls.append(_call("judge", resp))
        verdicts = _parse_verdicts(resp.text)
        for s in sentences:
            v = verdicts.get(s.id)
            if v is None:
                s.verdict, s.reason = "unsupported", "judge returned no verdict for this sentence"
            else:
                s.verdict, s.reason = v


def _total(timings: dict[str, float], t0: float, precomputed: bool) -> float:
    elapsed = (time.perf_counter() - t0) * 1000
    return round(elapsed + (timings.get("retrieval", 0.0) if precomputed else 0.0), 1)


def _parse_verdicts(text: str) -> dict[int, tuple[str, str]]:
    start, end = text.find("{"), text.rfind("}")
    try:
        data = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return {}
    out: dict[int, tuple[str, str]] = {}
    for v in data.get("verdicts", []):
        try:
            verdict = str(v["verdict"]).lower().strip()
            if verdict in ("supported", "partial", "unsupported"):
                out[int(v["id"])] = (verdict, str(v.get("reason", "")))
        except (KeyError, ValueError, TypeError):
            continue
    return out


def _call(role: str, resp: LLMResponse) -> dict:
    return {"role": role, **resp.to_dict()}


def _source(h: Hit) -> dict:
    return {"ref": h.ref, "type": h.type, "via": h.via, "chapter_title": h.chapter_title,
            "section_title": h.section_title, "url": h.url, "text": h.text}
