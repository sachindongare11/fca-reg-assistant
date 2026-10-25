"""Format retrieved provisions as the LLM's context."""

from html import escape

from fca_rag.config import PROVISION_TYPES
from fca_rag.retrieval.retriever import Hit

MAX_CHARS_HIT = 8000  # per retrieved provision
MAX_CHARS_XREF = 3000  # per cross-referenced provision
MAX_XREFS = 8


def provision_block(h: Hit, max_chars: int) -> str:
    text = h.text
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0] + "\n[... provision truncated for length ...]"
    attrs = (
        f'ref="{escape(h.ref)}" type="{PROVISION_TYPES.get(h.type, h.type)}" '
        f'section="{escape(h.section_title)}" chapter="{escape(h.chapter_title)}"'
    )
    if h.via.startswith("xref:"):
        attrs += f' cross_referenced_by="{escape(h.via[5:])}"'
    return f"<provision {attrs}>\n{text}\n</provision>"


def build_context(hits: list[Hit], expanded: list[Hit]) -> tuple[str, list[Hit]]:
    """Returns the context string and the provisions actually included (citable set)."""
    included = list(hits) + list(expanded[:MAX_XREFS])
    blocks = [provision_block(h, MAX_CHARS_HIT) for h in hits]
    blocks += [provision_block(h, MAX_CHARS_XREF) for h in expanded[:MAX_XREFS]]
    return "\n\n".join(blocks), included
