"""Retrieval metrics: python -m fca_rag.eval.retrieval [--questions eval/dev_retrieval.jsonl]

Per question, `relevant` lists acceptable provisions and `match` says how to score them:
  any: recall@k is 1 if any relevant provision is in the top k
  all: recall@k is the fraction of relevant provisions in the top k
MRR@10 uses the rank of the first relevant provision. Unanswerable questions (empty
`relevant`) are skipped here; refusal is scored at the generation stage.
"""

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path

from fca_rag.config import PROJECT_ROOT
from fca_rag.retrieval.retriever import MODES, Retriever

RESULTS_DIR = PROJECT_ROOT / "eval" / "results"


def recall_at(ranked: list[str], relevant: list[str], match: str, k: int) -> float:
    top = set(ranked[:k])
    hit = [r in top for r in relevant]
    return float(any(hit)) if match == "any" else sum(hit) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: list[str], k: int = 10) -> float:
    for i, ref in enumerate(ranked[:k], start=1):
        if ref in relevant:
            return 1.0 / i
    return 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, round(pct / 100 * (len(s) - 1))))
    return s[idx]


def run(questions: list[dict], configs: list[tuple[str, str, bool]], k: int = 5) -> dict:
    retriever = Retriever()
    retriever.warmup()
    results: dict = {"configs": {}, "per_question": []}
    per_q: dict[str, dict] = {q["id"]: {"id": q["id"], "kind": q["kind"], "question": q["question"],
                                         "relevant": q["relevant"], "runs": {}} for q in questions}
    for name, mode, lookup in configs:
        rows = []
        for q in questions:
            res = retriever.search(q["question"], mode=mode, k=10, expand=False, lookup=lookup)
            ranked = res.refs
            row = {
                "id": q["id"], "kind": q["kind"],
                "recall": recall_at(ranked, q["relevant"], q["match"], k),
                "rr": reciprocal_rank(ranked, q["relevant"]),
                "latency_ms": res.timings_ms["total"],
            }
            rows.append(row)
            per_q[q["id"]]["runs"][name] = {"top5": ranked[:k], "recall": row["recall"], "rr": row["rr"]}
        summary = {"mode": mode, "lookup": lookup, "n": len(rows),
                   f"recall@{k}": statistics.mean(r["recall"] for r in rows),
                   "mrr@10": statistics.mean(r["rr"] for r in rows),
                   "p50_ms": percentile([r["latency_ms"] for r in rows], 50),
                   "p95_ms": percentile([r["latency_ms"] for r in rows], 95),
                   "by_kind": {}}
        for kind in sorted({r["kind"] for r in rows}):
            sub = [r for r in rows if r["kind"] == kind]
            summary["by_kind"][kind] = {"n": len(sub), f"recall@{k}": statistics.mean(r["recall"] for r in sub),
                                        "mrr@10": statistics.mean(r["rr"] for r in sub)}
        results["configs"][name] = summary
    results["per_question"] = list(per_q.values())
    return results


def markdown(results: dict, k: int = 5) -> str:
    kinds = sorted({kind for c in results["configs"].values() for kind in c["by_kind"]})
    head = f"| config | recall@{k} | MRR@10 | " + " | ".join(f"recall@{k} ({kd})" for kd in kinds) + " | p50 ms | p95 ms |"
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for name, c in results["configs"].items():
        by = " | ".join(f"{c['by_kind'].get(kd, {}).get(f'recall@{k}', float('nan')):.2f}" for kd in kinds)
        lines.append(f"| {name} | {c[f'recall@{k}']:.3f} | {c['mrr@10']:.3f} | {by} | {c['p50_ms']:.0f} | {c['p95_ms']:.0f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--questions", default=str(PROJECT_ROOT / "eval" / "dev_retrieval.jsonl"))
    ap.add_argument("-k", type=int, default=5)
    args = ap.parse_args()

    questions = [json.loads(line) for line in open(args.questions, encoding="utf-8") if line.strip()]
    questions = [q for q in questions if q.get("relevant")]
    configs = [(m, m, True) for m in MODES] + [("hybrid_rerank (no lookup)", "hybrid_rerank", False)]
    results = run(questions, configs, args.k)
    results["questions_file"] = str(Path(args.questions).relative_to(PROJECT_ROOT))
    results["timestamp"] = datetime.now().isoformat(timespec="seconds")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"retrieval_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(results, indent=1))
    print(markdown(results, args.k))
    print(f"\n{len(questions)} questions -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
