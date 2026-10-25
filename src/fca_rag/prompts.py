"""Versioned prompt files in prompts/<name>_v<N>.md, each with "## system" and "## user"."""

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache

from fca_rag.config import PROJECT_ROOT

PROMPTS_DIR = PROJECT_ROOT / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str  # "answer"
    version: str  # "v1"
    system: str
    user_template: str
    sha: str  # short content hash, logged with every request

    @property
    def id(self) -> str:
        return f"{self.name}_{self.version}@{self.sha}"

    def render_user(self, **values: str) -> str:
        return _fill(self.user_template, values)

    def render_system(self, **values: str) -> str:
        return _fill(self.system, values)


def _fill(template: str, values: dict[str, str]) -> str:
    # str.replace, not str.format: provision text may contain braces.
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


@lru_cache
def load(name: str, version: str | None = None) -> Prompt:
    """Load prompts/<name>_<version>.md; latest version if not given."""
    if version is None:
        versions = sorted(
            (int(m[1]), p) for p in PROMPTS_DIR.glob(f"{name}_v*.md") if (m := re.search(r"_v(\d+)\.md$", p.name))
        )
        if not versions:
            raise FileNotFoundError(f"no prompt files for {name!r} in {PROMPTS_DIR}")
        path = versions[-1][1]
    else:
        path = PROMPTS_DIR / f"{name}_{version}.md"
    raw = path.read_text(encoding="utf-8")
    m = re.search(r"^## system\s*\n(.*?)^## user\s*\n(.*)\Z", raw, re.S | re.M)
    if not m:
        raise ValueError(f"{path.name}: expected '## system' and '## user' sections")
    return Prompt(
        name=name,
        version=re.search(r"_(v\d+)\.md$", path.name)[1],
        system=m[1].strip(),
        user_template=m[2].strip(),
        sha=hashlib.sha256(raw.encode()).hexdigest()[:12],
    )
