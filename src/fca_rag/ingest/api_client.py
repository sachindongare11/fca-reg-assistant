"""Client for the official FCA Handbook API (https://api.handbook.fca.org.uk).

Use is subject to the Handbook Terms & Conditions. Raw responses are cached under
data/raw/api/ (gitignored) so re-runs do not hit the API again.
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx

from fca_rag.config import RAW_DIR
from fca_rag.settings import load_dotenv

API_CACHE_DIR = RAW_DIR / "api"
DEFAULT_BASE = "https://api.handbook.fca.org.uk"
USER_AGENT = "fca-reg-assistant-portfolio/0.1"


def _uk_today() -> str:
    return datetime.now(ZoneInfo("Europe/London")).date().isoformat()


class HandbookAPI:
    def __init__(self, min_interval: float = 1.0, cache_dir: Path = API_CACHE_DIR, refresh: bool = False):
        load_dotenv()
        key = os.environ.get("FCA_HANDBOOK_API_KEY")
        if not key:
            raise RuntimeError("FCA_HANDBOOK_API_KEY is not set (see .env.example)")
        self.base = os.environ.get("FCA_HANDBOOK_API_BASE", DEFAULT_BASE).rstrip("/")
        self.min_interval = min_interval
        self.cache_dir = cache_dir
        self.refresh = refresh
        self.requests_made = 0
        self._last = 0.0
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {key}", "User-Agent": USER_AGENT},
            timeout=60,
        )

    def _post(self, path: str, body: dict, cache_name: str) -> dict:
        cache = self.cache_dir / cache_name
        if cache.exists() and not self.refresh:
            return json.loads(cache.read_text())
        for attempt in range(5):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            self.requests_made += 1
            r = self._http.post(f"{self.base}{path}", json=body)
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 2 ** attempt * 5)))
                continue
            if r.status_code >= 500 and attempt < 4:
                time.sleep(2 ** attempt * 5)
                continue
            r.raise_for_status()
            data = r.json()
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data, indent=1, ensure_ascii=False))
            return data
        r.raise_for_status()
        raise RuntimeError(f"{path}: gave up after repeated 429/5xx responses")

    def handbook_tree(self) -> dict:
        return self._post("/get_all_handbook_tree", {}, "tree.json")

    def chapter_provisions(self, chapter_id: str, metadata: bool = True) -> dict:
        body = {"chapter_id": chapter_id, "is_metadata_required": metadata}
        return self._post("/get_latest_handbook_provisions", body, f"chapters/{chapter_id}.json")

    def glossary(self, letter: str) -> dict:
        # The endpoint returns 500 when timeline_date is omitted, despite the docs saying it
        # is optional. Past dates are rejected, so send today's date in London.
        name = "hash" if letter == "#" else letter
        body = {"filter_by": letter, "timeline_date": _uk_today()}
        return self._post("/get_latest_glossary", body, f"glossary/{name}.json")
