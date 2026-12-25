"""Settings in one place. Anything read with os.getenv can be changed in the .env file."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env(path=ROOT / ".env"):
    """Tiny .env reader, so no extra dependency is needed. Environment variables that are not empty win."""
    if not path.exists():
        return
    data = path.read_bytes()
    encoding = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"  # PowerShell's ">" writes UTF-16
    for line in data.decode(encoding, errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and not os.environ.get(key):
            os.environ[key] = value


load_env()

# ---------------------------------------------------------------- where things are stored
DATA_DIR = Path(os.getenv("COMPANION_DATA") or ROOT / "data")  # database and vectors
PDF_DIR = ROOT / "static" / "notes"  # served by Streamlit, so a source can open at the right page

# ---------------------------------------------------------------- models (NVIDIA NIM)
BASE_URL = os.getenv("NIM_BASE_URL", "https://integrate.api.nvidia.com/v1")
# Chosen on worked problems (evals/RESULTS.md). The backup is from another maker, so one fault rarely hits both.
LLM_MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
LLM_BACKUP_MODEL = os.getenv("LLM_BACKUP_MODEL", "qwen/qwen4-35b-a3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nvidia/nemotron-3.5-embed-1b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.4"))
LLM_TOP_P = float(os.getenv("LLM_TOP_P", "0.95"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2500"))

# "off" in .env does without it. Keyword search always works.
USE_HOSTED_EMBEDDINGS = os.getenv("HOSTED_EMBEDDINGS", "on").lower() != "off"

# ---------------------------------------------------------------- notes
CHUNK_SIZE = 600  # characters
CHUNK_OVERLAP = 100
TOP_K = 8
