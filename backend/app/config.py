import os
from pathlib import Path

# Load .env from project root (parent of backend/) before reading vars.
# python-dotenv silently no-ops if the file doesn't exist; missing package
# is treated as "no .env support" so the app still boots from real env vars.
try:
    from dotenv import load_dotenv
    _PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    load_dotenv(_PROJECT_ROOT / ".env", override=False)
except ImportError:
    pass

STORAGE_DIR = Path(os.environ.get("DATAFORGE_STORAGE_DIR", "/tmp/dataforge"))
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

MAX_ROWS = 200_000
DEFAULT_EPSILON_EXACT = 0.001
DEFAULT_EPSILON_NEAR = 0.05

TEXT_LEN_THRESHOLD = 40
TEXT_UNIQUE_RATIO_THRESHOLD = 0.5

ID_UNIQUE_RATIO = 0.99
CONSTANT_TOP_FREQ = 0.99
MOSTLY_MISSING_RATIO = 0.5

LABEL_SCORE_ACCEPT = 0.5

# LLM (OpenAI-compatible). Leave OPENAI_API_KEY empty to disable AI Dataset Card
# generation — the endpoint will return a deterministic fallback markdown.
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "").strip() or None
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "").strip() or None
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini"
try:
    OPENAI_TIMEOUT_S = float(os.environ.get("OPENAI_TIMEOUT_S", "30"))
except ValueError:
    OPENAI_TIMEOUT_S = 30.0
