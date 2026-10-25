"""Print a sample of parsed provisions: python -m fca_rag.ingest.sample -n 8"""

import argparse
import random
import textwrap

from fca_rag.ingest import load_provisions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--ref", action="append", help="print specific refs instead of a sample")
    args = ap.parse_args()

    provisions = load_provisions()
    if args.ref:
        wanted = {r.upper().replace("  ", " ") for r in args.ref}
        chosen = [p for p in provisions if p.ref.upper() in wanted]
    else:
        # one of each type first, then fill randomly, so R/G/E/D all show up
        rng = random.Random(args.seed)
        by_type: dict[str, list] = {}
        for p in provisions:
            by_type.setdefault(p.type, []).append(p)
        chosen = [rng.choice(v) for _, v in sorted(by_type.items())]
        rest = [p for p in provisions if p not in chosen]
        chosen += rng.sample(rest, max(0, min(args.n - len(chosen), len(rest))))

    for p in chosen:
        flag = " [SYNTHETIC]" if p.synthetic else ""
        print("=" * 78)
        print(f"{p.ref}  ({p.type_label}){flag}{'  [deleted]' if p.deleted else ''}")
        print(f"  chapter : {p.sourcebook} {p.chapter} {p.chapter_title}")
        print(f"  section : {p.section} {p.section_title}")
        print(f"  xrefs   : {', '.join(p.cross_refs) or '-'}")
        print(f"  glossary: {', '.join(p.glossary_terms) or '-'}")
        print(f"  url     : {p.source_url}")
        print(f"  source  : {p.source}:{p.source_file}")
        for para in p.text.split("\n"):
            print(textwrap.fill(para, 76, initial_indent="  | ", subsequent_indent="  | "))
    print("=" * 78)


if __name__ == "__main__":
    main()
