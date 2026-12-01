"""Test setup: everything runs on the small sample file in a temporary folder,
with TF-IDF retrieval and a fake LLM, so tests are fast, free and offline,
and never touch your real data in data/processed."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_tmp = tempfile.mkdtemp(prefix="helpdesk_test_")
os.environ["DATA_DIR"] = _tmp
os.environ["RESULTS_DIR"] = str(Path(_tmp) / "results")
os.environ["MODELS_DIR"] = str(Path(_tmp) / "models")  # never read or overwrite your real models/
os.environ["RETRIEVER"] = "tfidf"
# Fixed values, so settings in your .env (thresholds, models) can't change test results
os.environ["MIN_SIMILARITY_TFIDF"] = "0.30"
os.environ["MIN_SIMILARITY_EMBEDDING"] = "0.55"
os.environ["EMBEDDING_MODEL"] = "BAAI/bge-small-en-v1.5"
for var in ("LLM_API_KEY", "OPENAI_API_KEY", "LLM_BASE_URL"):
    os.environ[var] = ""  # make sure tests never call a real LLM
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

subprocess.run(
    [sys.executable, str(ROOT / "src" / "prepare_data.py"), "--csv", str(ROOT / "data" / "sample_tickets.csv")],
    check=True, capture_output=True, env=os.environ.copy(),
)
