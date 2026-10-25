"""Ask a question: python -m fca_rag.generate "What does SYSC 6.1.1R require?" [--json]"""

import argparse
import json
import textwrap

from fca_rag.generate.answer import Answerer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("question")
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    args = ap.parse_args()

    result = Answerer().answer(args.question)
    if args.json:
        print(json.dumps(result.to_dict(), indent=1, default=str))
        return

    print(f"Q: {result.question}\n")
    print(result.answer + "\n")
    if result.refused:
        print(f"[refused: {result.refusal_reason}]")
    for s in result.flagged:
        print(f"  STRIPPED ({s.status}/{s.verdict or '-'}): {s.text}\n    reason: {s.reason}")
    for s in result.sentences:
        if s.verdict == "partial":
            print(f"  PARTIAL: {s.text}\n    reason: {s.reason}")
    print("\nSources:")
    for src in result.sources:
        tag = "" if src["via"] in ("search", "direct", "section") else f" ({src['via']})"
        print(f"  {src['ref']}{tag}  {src['url']}")
    calls = ", ".join(f"{c['role']}: {c['model']} {c['input_tokens']}+{c['output_tokens']} tok" for c in result.llm_calls)
    cost = "unknown (model not in pricing table)" if result.cost_usd is None else f"${result.cost_usd:.4f}"
    print(f"\n{calls}\ncost: {cost}  timings: {result.timings_ms}  prompts: {result.prompt_versions}")
    if result.draft and result.answer != result.draft:
        print("\nDraft before checks:\n" + textwrap.indent(result.draft, "  | "))


if __name__ == "__main__":
    main()
