"""Handbook reference parsing: normalising refs and extracting cross-references.

A full reference looks like "SYSC 6.1.1R": sourcebook, chapter.section.paragraph,
then a type letter. Chapters and paragraphs can carry a letter suffix ("SYSC 10A.1.1R").
"""

import re
from dataclasses import dataclass

from fca_rag.config import KNOWN_SOURCEBOOKS

_SB = "|".join(sorted(KNOWN_SOURCEBOOKS, key=len, reverse=True))
_NUM = r"\d+[A-Z]{0,3}"  # chapter/section: "6", "10A", "5ZA"
# Final paragraph segment: "1", "1A", "4-AA", "-2", "2-A". A letter suffix must not swallow
# the type letter ("6.1.1R"): accept a suffix only if a type letter follows it ("6.1.1AR"),
# or if the suffix cannot itself be a type letter. "6.1.1D"/"6.1.1E" stay ambiguous here;
# resolve_ref() settles them against the set of provisions that actually exist.
_LAST = r"-?\d+(?:-?[A-Z]{1,3}(?=[RGED]\b)|-?[ABCFHIJKLMNOPQSTUVWXYZ]{1,2}(?![A-Za-z]))?"

# Sourcebook-prefixed reference, with optional type. Matches "SYSC 6.1.1R",
# "SYSC 6.1.1 R", "COBS 4.2.1", and chapter/section refs "SYSC 6.1", "COBS 4".
PREFIXED_REF_RE = re.compile(
    rf"\b(?P<sb>{_SB})\s+(?P<num>{_NUM}(?:\.{_NUM}(?:\.{_LAST})?)?)(?:\s?(?P<type>[RGED])\b)?"
)

# Unprefixed provision ref inside a provision's own text, e.g. "6.1.4R".
# A type letter is required so we do not pick up "3.5 per cent" and similar.
LOCAL_REF_RE = re.compile(rf"(?<![\w.-])(?P<num>{_NUM}\.{_NUM}\.{_LAST})\s?(?P<type>[RGED])\b")

# "Principle 6", "Principles 6 and 7": the Principles are all set out in PRIN 2.1.1R.
PRINCIPLE_RE = re.compile(r"\bPrinciples?\s+\d+")
PRINCIPLES_REF = "PRIN 2.1.1R"

# Text allowed between refs in a list or range: "SYSC 4.1.1R, 4.1.2R and 4.1.4R", "... to 6.1.3R".
_LIST_JOIN_RE = re.compile(rf"(?:\s|,|and\b|or\b|to\b|-|–|{_NUM}\.{_NUM}\.{_LAST}\s?[RGED]\b)*")

# Glossary terms are italic in the Handbook; ingestion marks them as *term*.
GLOSSARY_RE = re.compile(r"\*([^*\n]+)\*")


@dataclass(frozen=True)
class Ref:
    sourcebook: str
    number: str  # "6.1.1", "6.1" or "6"
    type: str | None = None

    @property
    def level(self) -> str:
        return {1: "chapter", 2: "section", 3: "provision"}[self.number.count(".") + 1]

    def __str__(self) -> str:
        return f"{self.sourcebook} {self.number}{self.type or ''}"


def parse_ref(text: str) -> Ref | None:
    """Parse a single reference such as "sysc 6.1.1 r" into a canonical Ref."""
    m = PREFIXED_REF_RE.fullmatch(text.strip().upper())
    if not m:
        return None
    return Ref(m["sb"], m["num"], m["type"])


def find_refs(text: str) -> list[Ref]:
    """All sourcebook-prefixed references in free text (e.g. a user question)."""
    return [Ref(m["sb"], m["num"], m["type"]) for m in PREFIXED_REF_RE.finditer(text)]


def extract_cross_refs(text: str, own_sourcebook: str, own_ref: str | None = None) -> list[str]:
    """Cross-references from a provision's text, as canonical strings, de-duplicated in order.

    Unprefixed refs ("6.1.4R") are resolved against the provision's own sourcebook, unless
    they continue a list started by a prefixed ref ("COBS 4.2.1R and 4.2.4R" -> COBS).
    Ranges ("SYSC 6.1.1R to SYSC 6.1.3R") yield their endpoints only.
    """
    found: list[tuple[int, str]] = []
    prefixed: list[tuple[int, int, str]] = []  # (start, end, sourcebook)
    for m in PREFIXED_REF_RE.finditer(text):
        prefixed.append((m.start(), m.end(), m["sb"]))
        found.append((m.start(), str(Ref(m["sb"], m["num"], m["type"]))))
    for m in LOCAL_REF_RE.finditer(text):
        if any(s <= m.start() < e for s, e, _ in prefixed):
            continue
        sourcebook = own_sourcebook
        before = [p for p in prefixed if p[1] <= m.start()]
        if before and _LIST_JOIN_RE.fullmatch(text[before[-1][1] : m.start()]):
            sourcebook = before[-1][2]
        found.append((m.start(), str(Ref(sourcebook, m["num"], m["type"]))))

    for m in PRINCIPLE_RE.finditer(text):
        found.append((m.start(), PRINCIPLES_REF))

    seen: set[str] = set()
    out: list[str] = []
    for _, ref in sorted(found):
        if ref != own_ref and ref not in seen:
            seen.add(ref)
            out.append(ref)
    return out


def normalise_term(term: str) -> str:
    """Lower-case, collapse spaces, strip possessives: "Firm's" -> "firm", "clients’" -> "clients"."""
    term = " ".join(term.split()).lower().replace("\u2019", "'")
    return re.sub(r"(?:'s|s')$", lambda x: "s" if x[0] == "s'" else "", term)


def extract_glossary_terms(text: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in GLOSSARY_RE.finditer(text):
        term = normalise_term(m[1])
        if term not in seen:
            seen.add(term)
            out.append(term)
    return out


def resolve_ref(text: str, known: dict[str, str]) -> str | None:
    """Resolve a written ref against existing provisions.

    `known` maps "SB number" (no type) to the full ref, e.g. "SYSC 6.1.1A" -> "SYSC 6.1.1AG".
    Handles the "6.1.1D" + "R" ambiguity by trying the text with and without a final type
    letter. Returns the canonical ref, the parsed ref for chapter/section/unloaded targets,
    or None if the text is not a reference.
    """
    t = " ".join(text.replace("\u00a0", " ").split()).upper()
    t = re.sub(r"^(\w+ [\w.\-]+)\s([RGED])$", r"\1\2", t)  # "SYSC 6.1.1 R" -> "SYSC 6.1.1R"
    if t in known:
        return known[t]
    if t[-1:] in "RGED" and t[:-1] in known:
        return known[t[:-1]]
    ref = parse_ref(t)
    return str(ref) if ref else None
