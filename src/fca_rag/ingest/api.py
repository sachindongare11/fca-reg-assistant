"""Map Handbook API JSON (cached under data/raw/api/) to Provision records.

Unlike the PDF path there is no layout guessing: reference, type and hierarchy are fields.
Remaining work is HTML -> text, glossary/xref extraction, and resolving refs against the
set of provisions that exist.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString

from fca_rag.config import HANDBOOK_BASE_URL, LOADED_SOURCEBOOKS
from fca_rag.ingest.api_client import API_CACHE_DIR
from fca_rag.ingest.parser import ParseReport
from fca_rag.ingest.refs import extract_cross_refs, normalise_term, resolve_ref
from fca_rag.models import Provision

API_TYPES = {"Rules": "R", "Guidance": "G", "Evidential Provisions": "E", "Directions": "D"}
BLOCK_TAGS = {"p", "div", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "figure", "ul", "ol"}


@dataclass
class HtmlParts:
    text: str
    glossary: list[tuple[str, str]] = field(default_factory=list)  # (id, term)
    xrefs: list[str] = field(default_factory=list)  # link texts, e.g. "SYSC 6.1.1R"


def html_to_text(html: str) -> HtmlParts:
    soup = BeautifulSoup(html or "", "html.parser")
    glossary: list[tuple[str, str]] = []
    xrefs: list[str] = []

    for a in soup.find_all("a"):
        href = a.get("href", "")
        raw = a.get_text()
        term = " ".join(raw.replace("\xa0", " ").split())
        if m := re.match(r"^/glossary/([^/?#]+)", href):
            if term:
                glossary.append((m[1], term))
                lead = " " if raw[:1].isspace() else ""
                trail = " " if raw[-1:].isspace() else ""
                a.replace_with(NavigableString(f"{lead}*{term}*{trail}"))
        elif href.startswith("/handbook/") and term:
            xrefs.append(term)
    for span in soup.select("span.xref"):
        t = " ".join(span.get_text().split())
        if t and t not in xrefs:
            xrefs.append(t)

    # Tables -> one line per row, cells separated by " | ".
    for table in soup.find_all("table"):
        rows = []
        for tr in table.find_all("tr"):
            cells = [" ".join(td.get_text(" ").split()) for td in tr.find_all(["td", "th"])]
            if any(cells):
                rows.append(" | ".join(cells))
        table.replace_with(NavigableString("\n" + "\n".join(rows) + "\n"))

    for tag in soup.find_all(BLOCK_TAGS):
        tag.insert_after(NavigableString("\n"))
    text = soup.get_text().replace("\xa0", " ")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    text = re.sub(r" ([,.;:)])", r"\1", text)
    return HtmlParts(text=text, glossary=glossary, xrefs=xrefs)


_NAME_RE = re.compile(
    r"^(?P<sb>[A-Z]+)\s+(?P<id>(?:TP|Sch)?\s*\d+[A-Z]*(?:\.-?\d+[A-Z]*(?:-[A-Z]+)?)*"
    r"(?:\s+Annex\s+\d+[A-Z]*)?)\s*(?P<title>.*)$"
)


def split_name(name: str) -> tuple[str, str]:
    """"SYSC 6.1 Compliance" -> ("6.1", "Compliance"); "SYSC TP 1 Title" -> ("TP 1", "Title")."""
    m = _NAME_RE.match(name.strip())
    if not m:
        return name.strip(), ""
    return " ".join(m["id"].split()), m["title"].strip()


def full_ref(name: str, api_type: str) -> str:
    """ProvisionName + type letter, unless the name already ends with it.

    "SYSC 6.1.1" + Rules -> "SYSC 6.1.1R"; "COBS 4 Annex 1R" + Rules -> "COBS 4 Annex 1R";
    "COBS 19.5.19 G" + Guidance -> "COBS 19.5.19G". "SYSC 3.2.6G" + Guidance stays
    "SYSC 3.2.6GG": 6G is a paragraph number there.
    """
    name, letter = " ".join(name.split()), API_TYPES[api_type]
    if name.endswith(" " + letter):
        return name[:-2] + letter
    if re.search(r"\bAnnex \d+[A-Z]*$", name) and name.endswith(letter) and re.search(r"Annex \d+[A-Z]$", name):
        return name
    return name + letter


def _walk(node: dict):
    yield node
    for child in node.get("parts") or []:
        yield from _walk(child)


def section_index(tree: dict) -> dict[str, str]:
    """Section name -> entityId, for building deep links."""
    return {n["name"]: n["entityId"] for root in tree["tree"] for n in _walk(root) if n.get("type") == "section"}


def ingest_api(cache_dir: Path = API_CACHE_DIR) -> tuple[list[Provision], ParseReport]:
    report = ParseReport()
    tree = json.loads((cache_dir / "tree.json").read_text())
    sections = section_index(tree)
    chapters = json.loads((cache_dir / "chapters_index.json").read_text())

    drafts: list[tuple[dict, HtmlParts, str]] = []
    seen: dict[str, str] = {}
    for sourcebook, chapter_id, _ in chapters:
        if sourcebook not in LOADED_SOURCEBOOKS:
            continue
        path = cache_dir / "chapters" / f"{chapter_id}.json"
        if not path.exists():
            report.warnings.append(f"{chapter_id}: no cached response (404 or not fetched)")
            continue
        for rec in json.loads(path.read_text())["provision"]:
            name = rec["ProvisionName"].strip()
            api_type = rec.get("ProvisionType") or ""
            if api_type not in API_TYPES:
                report.unknown_types[api_type or "(blank)"] += 1
                report.skipped_blocks.append(f"{name} [{api_type or 'blank type'}]")
                continue
            parts = html_to_text(rec.get("Content") or "")
            if not parts.text:
                report.warnings.append(f"{name}: empty content, skipped")
                continue
            if name in seen:
                note = "identical duplicate" if seen[name] == parts.text else "duplicate with different text"
                report.warnings.append(f"{name}: {note}, kept first")
                continue
            seen[name] = parts.text
            drafts.append((rec, parts, chapter_id))

    known = {rec["ProvisionName"].strip().upper(): full_ref(rec["ProvisionName"], rec["ProvisionType"])
             for rec, _, _ in drafts}

    provisions: list[Provision] = []
    for rec, parts, chapter_id in drafts:
        name = rec["ProvisionName"].strip()
        sourcebook = name.split()[0]
        ref = known[name.upper()]
        chapter, chapter_title = split_name(rec.get("ChapterName", ""))
        section, section_title = split_name(rec.get("SectionName", ""))

        cross: list[str] = []
        for t in parts.xrefs + extract_cross_refs(parts.text, sourcebook):
            r = resolve_ref(t, known)
            if r and r != ref and r not in cross:
                cross.append(r)

        glossary_by_id: dict[str, str] = {}  # aligned id -> term, first occurrence wins
        for gid, term in parts.glossary:
            glossary_by_id.setdefault(gid, term)

        section_eid = sections.get(rec.get("SectionName", ""))
        url = f"{HANDBOOK_BASE_URL}/handbook/{chapter_id}"
        if section_eid:
            url += f"/{section_eid}"
        if rec.get("ProvisionId"):
            url += f"#{rec['ProvisionId']}"

        provisions.append(
            Provision(
                ref=ref,
                sourcebook=sourcebook,
                chapter=chapter,
                section=section,
                number=name.split(" ", 1)[1],
                type=API_TYPES[rec["ProvisionType"]],
                chapter_title=chapter_title,
                section_title=section_title,
                text=parts.text,
                cross_refs=cross,
                glossary_terms=[normalise_term(t) for t in glossary_by_id.values()],
                glossary_ids=list(glossary_by_id),
                source="api",
                source_file=f"api/chapters/{chapter_id}.json",
                synthetic=False,
                url=url,
                provision_id=rec.get("ProvisionId"),
                effective_date=rec.get("ProvisionDate"),
                instruments=[m["name"] for m in rec.get("metaData") or [] if m.get("Tag") == "Legal Instruments"],
            )
        )
    for p in provisions:
        report.provisions += 1
        report.by_type[p.type] += 1
        report.by_chapter[f"{p.sourcebook} {p.chapter}"] += 1
    return provisions, report


def ingest_glossary(cache_dir: Path = API_CACHE_DIR) -> list[dict]:
    """Glossary entries from cached responses: {id, term, definition}."""
    entries = []
    for path in sorted((cache_dir / "glossary").glob("*.json")):
        for g in json.loads(path.read_text()).get("glossary", []):
            entries.append(
                {"id": g["TermId"], "term": g["Term"].strip(), "definition": html_to_text(g.get("GlossaryHtml") or "").text}
            )
    return entries


def fetch_all(refresh: bool = False) -> int:
    """Fetch tree, chapter provisions and glossary into the cache. Returns requests made."""
    import string

    import httpx

    from fca_rag.ingest.api_client import HandbookAPI

    api = HandbookAPI(refresh=refresh)
    tree = api.handbook_tree()
    chapters = [
        (n["contains"], c["entityId"], c["name"])
        for root in tree["tree"]
        for n in _walk(root)
        if n.get("type") == "sourcebook" and n.get("contains") in LOADED_SOURCEBOOKS
        for c in n.get("parts") or []
        if c.get("type") == "chapter"
    ]
    (api.cache_dir / "chapters_index.json").write_text(json.dumps(chapters, indent=1))
    empty_path = api.cache_dir / "chapters_404.json"
    empty = set() if refresh or not empty_path.exists() else set(json.loads(empty_path.read_text()))
    for _, chapter_id, name in chapters:
        if chapter_id in empty:
            continue
        try:
            api.chapter_provisions(chapter_id)
        except httpx.HTTPStatusError as e:
            if e.response.status_code != 404:  # 404 = chapter has no provisions (e.g. Sch 4)
                raise
            empty.add(chapter_id)
    empty_path.write_text(json.dumps(sorted(empty)))
    for letter in list(string.ascii_uppercase) + ["#"]:
        api.glossary(letter)
    return api.requests_made
