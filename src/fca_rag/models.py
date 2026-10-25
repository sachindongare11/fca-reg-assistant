"""Data model for a parsed Handbook provision."""

from typing import Literal

from pydantic import BaseModel, Field

from fca_rag.config import HANDBOOK_BASE_URL, PROVISION_TYPES

ProvisionType = Literal["R", "G", "E", "D"]


class Provision(BaseModel):
    """One numbered provision, e.g. SYSC 6.1.1R. This is the unit of chunking."""

    ref: str  # canonical reference, e.g. "SYSC 6.1.1R", "COBS 10 Annex 1G"
    sourcebook: str  # "SYSC"
    chapter: str  # "6", "TP 1"
    section: str  # "6.1", "10 Annex 1"
    number: str  # "6.1.1", "6.1.2-A", "10 Annex 1"
    type: ProvisionType
    chapter_title: str
    section_title: str
    text: str
    cross_refs: list[str] = Field(default_factory=list)  # canonical refs, type may be absent
    glossary_terms: list[str] = Field(default_factory=list)
    glossary_ids: list[str] = Field(default_factory=list)  # Handbook glossary ids, e.g. "G430"
    deleted: bool = False
    source: Literal["synthetic", "pdf", "api"]
    source_file: str
    synthetic: bool
    url: str = ""  # exact deep link when known (API source)
    provision_id: str | None = None  # Handbook anchor id, e.g. "p17643"
    effective_date: str | None = None
    instruments: list[str] = Field(default_factory=list)  # amending legal instruments

    @property
    def id(self) -> str:
        return self.ref

    @property
    def type_label(self) -> str:
        return PROVISION_TYPES[self.type]

    @property
    def source_url(self) -> str:
        # Note Handbook T&Cs clause 40 restricts deep links to the home page.
        if self.url:
            return self.url
        section = self.section.split(".", 1)[-1]
        return f"{HANDBOOK_BASE_URL}/handbook/{self.sourcebook}/{self.chapter}/{section}"
