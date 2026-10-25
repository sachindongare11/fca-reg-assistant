"""Container start-up: make sure an index exists, then start the API.

  python -m fca_rag.api.bootstrap

If the provisions table is empty it builds the index from, in order of preference:
  1. data/processed/provisions.jsonl (from an earlier ingestion)
  2. the Handbook API, if FCA_HANDBOOK_API_KEY is set (cached under data/raw/api/)
  3. the synthetic placeholder sourcebooks, with a warning
"""

import os
import subprocess
import sys

from fca_rag import settings
from fca_rag.config import PROVISIONS_PATH
from fca_rag.db import connect, create_audit_schema


def provisions_indexed() -> int:
    with connect() as conn:
        create_audit_schema(conn)
        exists = conn.execute("SELECT to_regclass('public.provisions') AS t").fetchone()["t"]
        if not exists:
            return 0
        return conn.execute("SELECT count(*) AS n FROM provisions").fetchone()["n"]


def run(*args: str) -> None:
    print("bootstrap:", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def main() -> None:
    n = provisions_indexed()
    if n:
        print(f"bootstrap: index has {n} provisions", flush=True)
    else:
        if not PROVISIONS_PATH.exists():
            if settings.get("FCA_HANDBOOK_API_KEY"):
                run("fca_rag.ingest", "--source", "api", "--fetch")
            else:
                print("bootstrap: WARNING no Handbook data or API key; indexing SYNTHETIC placeholder data", flush=True)
                run("fca_rag.ingest", "--source", "synthetic")
        run("fca_rag.index")
    host, port = os.environ.get("API_HOST", "0.0.0.0"), os.environ.get("API_PORT", "8000")
    os.execvp("uvicorn", ["uvicorn", "fca_rag.api.main:app", "--host", host, "--port", port])


if __name__ == "__main__":
    main()
