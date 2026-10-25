"""python -m fca_rag.ingest --source synthetic|pdf|api [--fetch]"""

import argparse
import json
import sys

from fca_rag.config import PROCESSED_DIR, PROVISIONS_PATH
from fca_rag.ingest import dangling_refs, ingest_api_source, ingest_pdfs, ingest_synthetic, write_provisions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["synthetic", "pdf", "api"], default="synthetic")
    ap.add_argument("--fetch", action="store_true", help="api: fetch uncached responses first")
    ap.add_argument("--refresh", action="store_true", help="api: re-fetch everything")
    args = ap.parse_args()

    if args.source == "api":
        if args.fetch or args.refresh:
            from fca_rag.ingest.api import fetch_all

            print(f"api requests made: {fetch_all(refresh=args.refresh)}")
        from fca_rag.ingest.api import ingest_glossary

        glossary = ingest_glossary()
        with (PROCESSED_DIR / "glossary.jsonl").open("w", encoding="utf-8") as f:
            for g in glossary:
                f.write(json.dumps(g, ensure_ascii=False) + "\n")
        print(f"glossary entries: {len(glossary)} -> {PROCESSED_DIR / 'glossary.jsonl'}")
    loaders = {"synthetic": ingest_synthetic, "pdf": ingest_pdfs, "api": ingest_api_source}
    provisions, report = loaders[args.source]()
    write_provisions(provisions)

    print(f"source: {args.source}")
    if args.source == "synthetic":
        print("  NOTE: synthetic placeholder data, not authoritative Handbook text")
    print(f"provisions: {report.provisions} -> {PROVISIONS_PATH}")
    print(f"by type: {dict(sorted(report.by_type.items()))}")
    print(f"by chapter: {dict(report.by_chapter)}")
    print(f"deleted: {sum(p.deleted for p in provisions)}")
    print(f"with cross-refs: {sum(bool(p.cross_refs) for p in provisions)}")
    print(f"with glossary terms: {sum(bool(p.glossary_terms) for p in provisions)}")
    print(f"noise lines dropped: {report.noise_lines}")
    if report.unknown_types:
        print(f"unknown provision types (skipped): {dict(report.unknown_types)}")
    if report.skipped_blocks:
        print(f"skipped ({len(report.skipped_blocks)}): {report.skipped_blocks[:6]}")
    if report.orphan_lines:
        print(f"orphan lines ({len(report.orphan_lines)}), first 5:")
        for line in report.orphan_lines[:5]:
            print(f"  | {line[:100]}")
    dangling = dangling_refs(provisions)
    if dangling:
        print(f"unresolved cross-refs into loaded sourcebooks ({sum(map(len, dangling.values()))}):")
        for ref, targets in list(dangling.items())[:10]:
            print(f"  {ref} -> {', '.join(targets)}")
    if report.warnings:
        print(f"warnings ({len(report.warnings)}):")
        for w in report.warnings[:20]:
            print(f"  - {w}")
    return 0 if provisions else 1


if __name__ == "__main__":
    sys.exit(main())
