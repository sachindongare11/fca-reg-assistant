"""Line-oriented parser for Handbook text in its printed layout.

Both ingestion paths produce the same line format, so this is the only parser:

    SYSC 6: Compliance, internal audit and financial crime      <- chapter header
    6.1 Compliance                                              <- section header
    6.1.1 R  A *firm* must establish ...                        <- provision header
    (1) continuation / sub-paragraphs ...

Italic glossary terms arrive marked as *term*. A provision's text runs until the next
provision, section or chapter header, so text never crosses a provision boundary.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

from fca_rag.config import PROVISION_TYPES
from fca_rag.ingest.refs import extract_cross_refs, extract_glossary_terms
from fca_rag.models import Provision

_NUM = r"\d+[A-Z]?"
SUBPARA_RE = re.compile(r"^\((?:\d+[A-Z]?|[a-z]{1,2}|[ivxl]+)\)\s")
NOISE_RES = [
    re.compile(r"^\s*page\s+\d+(\s+of\s+\d+)?\s*$", re.I),
    re.compile(r"^\s*\d+\s*$"),
    re.compile(r"www\.handbook\.fca\.org\.uk", re.I),
    re.compile(r"^\s*■?\s*Release\s+\d+", re.I),
    re.compile(r"\.{5,}\s*\d*\s*$"),  # table-of-contents dot leaders
    re.compile(r"^\s*©"),
]


@dataclass
class ParseReport:
    provisions: int = 0
    by_type: Counter = field(default_factory=Counter)
    by_chapter: Counter = field(default_factory=Counter)
    noise_lines: int = 0
    orphan_lines: list[str] = field(default_factory=list)  # text outside any provision
    unknown_types: Counter = field(default_factory=Counter)
    skipped_blocks: list[str] = field(default_factory=list)  # annexes, schedules, TP
    warnings: list[str] = field(default_factory=list)

    def merge(self, other: "ParseReport") -> None:
        self.provisions += other.provisions
        self.by_type.update(other.by_type)
        self.by_chapter.update(other.by_chapter)
        self.noise_lines += other.noise_lines
        self.orphan_lines += other.orphan_lines
        self.unknown_types.update(other.unknown_types)
        self.skipped_blocks += other.skipped_blocks
        self.warnings += other.warnings


def _num_key(num: str) -> tuple:
    """Sort key for "6.1.4A" -> ((6,''), (1,''), (4,'A'))."""
    parts = []
    for p in num.split("."):
        m = re.fullmatch(r"(\d+)([A-Z]?)", p)
        parts.append((int(m[1]), m[2]))
    return tuple(parts)


def _join_lines(lines: list[str]) -> str:
    """Rejoin wrapped lines; keep paragraph and sub-paragraph breaks."""
    paras: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            if paras and paras[-1] != "":
                paras.append("")
            continue
        if not paras or paras[-1] == "" or SUBPARA_RE.match(line):
            paras.append(line)
        elif paras[-1].endswith("-") and line[:1].islower():
            paras[-1] = paras[-1][:-1] + line
        elif paras[-1].endswith("*") and line.startswith("*"):
            paras[-1] = paras[-1][:-1] + " " + line[1:]  # italic term wrapped across lines
        else:
            paras[-1] += " " + line
    return "\n".join(p for p in paras if p).strip()


class HandbookParser:
    def __init__(self, sourcebook: str, source: str, source_file: str):
        sb = re.escape(sourcebook)
        self.sourcebook = sourcebook
        self.source = source
        self.source_file = source_file
        self.chapter_re = re.compile(rf"^{sb}\s+(?P<ch>{_NUM})\s*:?\s+(?P<title>[A-Z].*)$")
        self.section_re = re.compile(rf"^(?:{sb}\s+)?(?P<sec>{_NUM}\.{_NUM})\s+(?P<title>[A-Z].*)$")
        # Header has a space before the type ("6.1.1 R"); in-text refs do not ("6.1.1R").
        self.provision_re = re.compile(
            rf"^(?:{sb}\s+)?(?P<num>{_NUM}\.{_NUM}\.{_NUM})\s+(?P<type>[A-Z]{{1,2}})\b\s*(?P<rest>.*)$"
        )
        # Annexes, schedules and transitional provisions are not numbered provisions.
        self.block_re = re.compile(rf"^{sb}\s+(?:{_NUM}\s+)?(?:Annex|Sch|Schedule|TP)\b")

    def parse(self, lines: list[str]) -> tuple[list[Provision], ParseReport]:
        report = ParseReport()
        provisions: list[Provision] = []
        seen: set[str] = set()

        chapter = chapter_title = section = section_title = ""
        current: dict | None = None  # provision being accumulated
        last_num: str | None = None
        in_skipped_block = False

        def flush() -> None:
            nonlocal current
            if current is None:
                return
            p = self._build(current, report)
            current = None
            if p is None:
                return
            if p.ref in seen:
                report.warnings.append(f"duplicate {p.ref} ignored")
                return
            seen.add(p.ref)
            provisions.append(p)

        for raw in lines:
            line = raw.rstrip()
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if stripped and any(r.search(stripped) for r in NOISE_RES):
                report.noise_lines += 1
                continue

            if self.block_re.match(stripped):
                flush()
                in_skipped_block = True
                report.skipped_blocks.append(stripped)
                continue

            m = self.chapter_re.match(stripped)
            if m and (not chapter or _num_key(m["ch"]) > _num_key(chapter)):
                flush()
                in_skipped_block = False
                chapter, chapter_title = m["ch"], m["title"].strip()
                section = section_title = ""
                last_num = None
                continue

            if m := self.section_re.match(stripped):
                sec_chapter = m["sec"].split(".")[0]
                later = not section or _num_key(m["sec"]) > _num_key(section)
                if (not chapter or sec_chapter == chapter) and later:
                    flush()
                    in_skipped_block = False
                    if not chapter:
                        chapter = sec_chapter
                        report.warnings.append(f"section {m['sec']} seen before any chapter header")
                    section, section_title = m["sec"], m["title"].strip()
                    last_num = None
                    continue

            if m := self.provision_re.match(stripped):
                num = m["num"]
                monotonic = last_num is None or _num_key(num) > _num_key(last_num)
                in_section = section and num.startswith(section + ".")
                if monotonic and (in_section or not section):
                    flush()
                    in_skipped_block = False
                    if not section:
                        section = ".".join(num.split(".")[:2])
                        report.warnings.append(f"{num} has no section header")
                    current = {
                        "num": num, "type": m["type"], "lines": [m["rest"]],
                        "chapter": chapter, "chapter_title": chapter_title,
                        "section": section, "section_title": section_title,
                    }
                    last_num = num
                    continue
                if not monotonic and current is not None:
                    report.warnings.append(
                        f"line starting {num}{m['type']} treated as continuation of {current['num']}"
                    )

            if in_skipped_block:
                continue
            if current is not None:
                current["lines"].append(line)
            elif stripped:
                report.orphan_lines.append(stripped)

        flush()
        for p in provisions:
            report.provisions += 1
            report.by_type[p.type] += 1
            report.by_chapter[f"{p.sourcebook} {p.chapter}"] += 1
        return provisions, report

    def _build(self, cur: dict, report: ParseReport) -> Provision | None:
        ref = f"{self.sourcebook} {cur['num']}{cur['type']}"
        if cur["type"] not in PROVISION_TYPES:
            report.unknown_types[cur["type"]] += 1
            report.warnings.append(f"{ref}: unknown provision type {cur['type']!r}, skipped")
            return None
        text = _join_lines(cur["lines"])
        if not text:
            report.warnings.append(f"{ref}: empty text")
        if not cur["chapter_title"] or not cur["section_title"]:
            report.warnings.append(f"{ref}: missing chapter or section title")
        return Provision(
            ref=ref,
            sourcebook=self.sourcebook,
            chapter=cur["chapter"],
            section=cur["section"],
            number=cur["num"],
            type=cur["type"],
            chapter_title=cur["chapter_title"],
            section_title=cur["section_title"],
            text=text,
            cross_refs=extract_cross_refs(text, self.sourcebook, own_ref=ref),
            glossary_terms=extract_glossary_terms(text),
            deleted=text.strip("[] ").lower() == "deleted",
            source=self.source,
            source_file=self.source_file,
            synthetic=self.source == "synthetic",
        )
