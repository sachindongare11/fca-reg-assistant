"""Static configuration: which sourcebooks are loaded and where data lives."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
PROCESSED_DIR = DATA_DIR / "processed"
PROVISIONS_PATH = PROCESSED_DIR / "provisions.jsonl"

# Sourcebooks in scope. Adding one = add it here and drop its PDF into data/raw/.
LOADED_SOURCEBOOKS: dict[str, str] = {
    "PRIN": "Principles for Businesses",
    "SYSC": "Senior Management Arrangements, Systems and Controls",
    "COBS": "Conduct of Business Sourcebook",
}

# Every Handbook module code we recognise when extracting cross-references,
# including ones not loaded (those refs are kept but will not resolve).
KNOWN_SOURCEBOOKS: frozenset[str] = frozenset(
    {
        "PRIN", "SYSC", "COBS", "COND", "GEN", "FEES", "FIT", "APER", "COCON",
        "TC", "SUP", "DEPP", "DISP", "COMP", "COAF", "CASS", "MAR", "ICOBS",
        "MCOB", "BCOBS", "CONC", "CMCOB", "PROD", "PERG", "EG", "FCG", "FCTR",
        "GENPRU", "BIPRU", "IFPRU", "INSPRU", "IPRU", "MIPRU", "MIFIDPRU",
        "COLL", "FUND", "REC", "LR", "UKLR", "PR", "PRM", "DTR", "CREDS",
        "ESG", "CTPS", "RCB", "SERV", "WDPG", "BENCH", "TP",
    }
)

# Provision type codes and their meaning in the Handbook.
PROVISION_TYPES: dict[str, str] = {
    "R": "rule",
    "G": "guidance",
    "E": "evidential provision",
    "D": "direction",
}

HANDBOOK_BASE_URL = "https://handbook.fca.org.uk"
# Handbook T&Cs clause 40 permits links to the home page only, so user-facing source links
# point here and show the provision reference as text. Deep links stay internal (audit).
HANDBOOK_HOME_URL = "https://www.handbook.fca.org.uk/"
