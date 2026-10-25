"""Ingestion: source files -> data/processed/provisions.jsonl."""

import json
from pathlib import Path

from fca_rag.config import LOADED_SOURCEBOOKS, PROVISIONS_PATH, RAW_DIR, SYNTHETIC_DIR
from fca_rag.ingest.parser import HandbookParser, ParseReport
from fca_rag.models import Provision


def ingest_synthetic(directory: Path = SYNTHETIC_DIR) -> tuple[list[Provision], ParseReport]:
    provisions: list[Provision] = []
    report = ParseReport()
    for path in sorted(directory.glob("*.txt")):
        sourcebook = path.stem.upper()
        if sourcebook not in LOADED_SOURCEBOOKS:
            report.warnings.append(f"{path.name}: {sourcebook} not in LOADED_SOURCEBOOKS, skipped")
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        parsed, r = HandbookParser(sourcebook, "synthetic", path.name).parse(lines)
        provisions += parsed
        report.merge(r)
    return provisions, report


def ingest_pdfs(directory: Path = RAW_DIR) -> tuple[list[Provision], ParseReport]:
    from fca_rag.ingest.pdf import detect_sourcebook, pdf_to_lines

    provisions: list[Provision] = []
    report = ParseReport()
    pdfs = sorted(directory.glob("*.pdf"))
    if not pdfs:
        report.warnings.append(f"no PDFs found in {directory}")
    for path in pdfs:
        lines = pdf_to_lines(path)
        sourcebook = detect_sourcebook(path, lines)
        if sourcebook not in LOADED_SOURCEBOOKS:
            report.warnings.append(f"{path.name}: sourcebook {sourcebook!r} not loaded, skipped")
            continue
        parsed, r = HandbookParser(sourcebook, "pdf", path.name).parse(lines)
        provisions += parsed
        report.merge(r)
    return provisions, report


def ingest_api_source() -> tuple[list[Provision], ParseReport]:
    from fca_rag.ingest.api import ingest_api

    return ingest_api()


def write_provisions(provisions: list[Provision], path: Path = PROVISIONS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for p in provisions:
            f.write(p.model_dump_json() + "\n")


def load_provisions(path: Path = PROVISIONS_PATH) -> list[Provision]:
    with path.open(encoding="utf-8") as f:
        return [Provision.model_validate(json.loads(line)) for line in f if line.strip()]


def dangling_refs(provisions: list[Provision]) -> dict[str, list[str]]:
    """Cross-refs into loaded sourcebooks that do not resolve to a parsed provision/section."""
    refs = {p.ref for p in provisions}
    untyped = {f"{p.sourcebook} {p.number}" for p in provisions}
    sections = {f"{p.sourcebook} {p.section}" for p in provisions}
    chapters = {f"{p.sourcebook} {p.chapter}" for p in provisions}
    known = refs | untyped | sections | chapters
    out: dict[str, list[str]] = {}
    for p in provisions:
        for ref in p.cross_refs:
            if ref.split()[0] in LOADED_SOURCEBOOKS and ref not in known:
                out.setdefault(p.ref, []).append(ref)
    return out
