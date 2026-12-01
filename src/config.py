"""Central settings for the project. Change things here, not inside each script."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Read settings from .env BEFORE any os.getenv below (thresholds, retriever, model...).
# Variables already set in the shell win over .env.
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass
DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))  # tests point this at a temp folder
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
RESULTS = Path(os.getenv("RESULTS_DIR", ROOT / "results"))
INDEX_DIR = DATA_DIR / "index"
SAMPLE_CSV = ROOT / "data" / "sample_tickets.csv"

# Public dataset on Hugging Face: support tickets with subject, body, answer, queue, priority, language
HF_DATASET = "Tobi-Bueck/customer-support-tickets"

# Queues we treat as "IT support". Run prepare_data.py once and check the printed queue counts;
# adjust this list if the dataset uses different names.
IT_QUEUES = [
    "Technical Support",
    "IT Support",
    "Product Support",
    "Service Outages and Maintenance",
]

# Baseline embedding model (small, fast, runs on CPU). Week 2 = fine-tune this.
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

# Week 2: where the synthetic queries and the fine-tuned model go
DATA_SYNTHETIC = DATA_DIR / "synthetic"
MODELS_DIR = Path(os.getenv("MODELS_DIR", ROOT / "models"))  # tests point this at a temp folder
FINETUNED_MODEL = MODELS_DIR / "bge-small-it-helpdesk"

# "Does this answer contain a real fix?" (label_fixes.py)
DATA_LABELS = DATA_DIR / "labels"
FIX_CLASSIFIER = MODELS_DIR / "fix_classifier.joblib"

# LLM used to write synthetic queries. Any OpenAI-compatible API works:
#   Groq (free tier):  LLM_BASE_URL=https://api.groq.com/openai/v1   LLM_MODEL=openai/gpt-oss-20b
#   Ollama (local):    LLM_BASE_URL=http://localhost:11434/v1        LLM_MODEL=llama3.1
#   OpenAI:            leave LLM_BASE_URL empty                       LLM_MODEL=gpt-4o-mini
# Set them as environment variables (or in a .env file), plus LLM_API_KEY.
EVAL_QUERIES_N = 200      # tickets used for the held-out retrieval test set
QUERIES_PER_TICKET = 2    # training queries written per ticket

# Weeks 4-6: the copilot
RETRIEVER = os.getenv("RETRIEVER", "embedding")   # "embedding" or "tfidf" (tfidf needs no model download)
TOP_K = int(os.getenv("TOP_K", "4"))               # past tickets shown to the LLM
# Below this similarity the copilot escalates to a human instead of guessing.
# Scores differ per method, so each has its own default. Tune on your own data.
MIN_SIMILARITY = {
    "embedding": float(os.getenv("MIN_SIMILARITY_EMBEDDING", "0.55")),
    "tfidf": float(os.getenv("MIN_SIMILARITY_TFIDF", "0.30")),
}
# Run `python src/tune_threshold.py` to pick these from your own data.
# Optional, for the cost estimate: your LLM's price in USD per 1M tokens
LLM_PRICE_IN = float(os.getenv("LLM_PRICE_IN", "0"))
LLM_PRICE_OUT = float(os.getenv("LLM_PRICE_OUT", "0"))

TEST_SIZE = 0.15      # share of tickets held out as "new tickets" for evaluation
RANDOM_SEED = 42
MIN_BODY_CHARS = 20   # drop tickets that are too short to be useful

for p in (DATA_RAW, DATA_PROCESSED, RESULTS, INDEX_DIR, DATA_SYNTHETIC, MODELS_DIR, DATA_LABELS):
    p.mkdir(parents=True, exist_ok=True)
