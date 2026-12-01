# IT Helpdesk Copilot

An AI assistant that resolves IT support tickets by learning from past solutions,
with fine-tuned retrieval, hallucination detection and cost optimisation.

> **Status:** Week 1 ✅ baseline search · Week 2 ✅ fine-tuned embeddings · Weeks 4–6 ✅ RAG copilot, API, web app, Docker, tests
>
> **Live demo:** _add your Hugging Face Space link here_ · **Step-by-step guide:** [HOW_TO_RUN.md](HOW_TO_RUN.md)

## The problem
IT support teams answer the same problems again and again ("VPN keeps dropping",
"account locked", "Outlook not syncing"). This project retrieves similar past tickets
and (later) drafts a grounded fix, so common tickets get answered in seconds.

## Architecture
```
              ┌──────────── Streamlit web app (app/) ────────────┐
              │                       │                          │
New ticket ──▶│  FastAPI  /ask (api/) ──▶ Copilot (src/copilot.py)│
              └──────────────────────────┬───────────────────────┘
                                         ▼
          Retriever (fine-tuned bge-small / TF-IDF) → top-k past tickets
                                         │
               best similarity < threshold? ──yes──▶ ESCALATE to a human
                                         │ no
                                         ▼
          LLM drafts a reply using ONLY those tickets, citing them [T00042]
                                         │
          citation check: cites a ticket it wasn't given? ──▶ flagged
                                         ▼
                 answer + sources + latency + tokens + cost
```
Planned next: hallucination detector, semantic cache, LLM-as-a-judge, vLLM serving benchmark.

### Design choices
- **Escalate rather than guess.** If nothing similar exists, or the LLM says the past tickets
  don't cover it, the ticket goes to a human. The threshold is tuned on data (`tune_threshold.py`),
  not guessed.
- **Grounded and checkable.** Every step cites a past ticket; citations to tickets that were not
  retrieved are flagged.
- **Never down.** If the LLM fails or is rate-limited, the copilot returns the closest past fix.
- **Works without an LLM** (extractive mode), useful for demos and tests.
- **Tested.** `pytest` covers retrieval, escalation, citation checking, LLM failure and the API,
  using a fake LLM so tests are free and offline.

## Results

### Week 2: can the search engine find the exact original ticket?
An LLM rewrote held-out tickets as new messages from different employees, in different words.
The search engine must find the one original ticket out of the whole knowledge base.
These tickets were never used for training.

<!-- paste results/retrieval_latest.md here after running evaluate_retrieval.py -->
| Method | Recall@1 | Recall@5 | Recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|
| TF-IDF (keywords) | – | – | – | – | – |
| bge-small (off-the-shelf) | – | – | – | – | – |
| **bge-small fine-tuned on IT tickets** | – | – | – | – | – |

Fine-tuned model: `https://huggingface.co/YOUR-USERNAME/bge-small-it-helpdesk`

### Week 1: category-level baseline
Relevant = retrieved ticket is in the same queue as the query ticket.

<!-- paste results/baseline_latest.md here after running evaluate.py -->
| Method | Hit@1 | Hit@5 | P@5 | MRR@10 | kNN-Acc | ms/query |
|---|---|---|---|---|---|---|
| TF-IDF | – | – | – | – | – | – |
| bge-small (off-the-shelf) | – | – | – | – | – | – |

## Quick start
Full walkthrough: **[HOW_TO_RUN.md](HOW_TO_RUN.md)**. Short version:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd src
```

**Week 1: baseline**
```bash
python prepare_data.py              # download + clean + split the dataset
python build_index.py               # embed the knowledge base
python search.py "VPN keeps disconnecting when working from home"
python evaluate.py                  # category-level metrics -> results/
```

**Week 2: fine-tuning** (easiest on a free Colab GPU: open `notebooks/week2_finetune_colab.ipynb`)
```bash
cp ../.env.example ../.env          # then add your Groq / Ollama / OpenAI settings
python generate_queries.py          # LLM writes the test set + training pairs (resumable)
python finetune_embeddings.py       # trains, prints before/after on validation tickets
python evaluate_retrieval.py        # the before/after table for this README
python search.py "my vpn keeps kicking me off" --model finetuned
```

**Weeks 4–6: copilot, API and web app**
```bash
python copilot.py "My VPN drops every 10 minutes at home"
python tune_threshold.py            # pick the escalation threshold from data
cd ..
pytest -q                           # tests (offline, fake LLM)
uvicorn api.main:app --port 8000    # API  -> http://localhost:8000/docs
streamlit run app/streamlit_app.py  # web app
docker compose up --build           # both, in containers
```

Offline smoke test (no downloads, no API key):
```bash
python prepare_data.py --csv ../data/sample_tickets.csv
python evaluate.py --methods tfidf
python generate_queries.py --mode subject
```

## How the fine-tuning works
- **Training data:** for ~1,500 past tickets, an LLM writes 2 new messages describing the same problem
  in different words → (query, ticket) pairs.
- **Loss:** `MultipleNegativesRankingLoss` pulls each query towards its own ticket and pushes it away from
  every other ticket in the batch (in-batch negatives), so bigger batches give more negatives.
- **No leakage:** the evaluation tickets are split off before any training data is generated, and the
  validation split is made by ticket, not by row.
- **Batch sampler:** `NO_DUPLICATES`, so two queries for the same ticket never appear in one batch as
  false "negatives".

## Data
[Tobi-Bueck/customer-support-tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)
on Hugging Face: 61,765 tickets → 28,261 English → 23,617 after cleaning and de-duplication →
14,979 in IT queues (Technical Support, IT Support, Product Support, Service Outages) before the fix filter below.

**Data quality finding.** Many answers in this synthetic dataset contain no fix at all; they only ask
for more details (*"please provide your account number and a convenient time for a callback"*).
In testing, the LLM correctly refused to answer from such tickets and escalated. `prepare_data.py`
drops answers with no real fix before indexing, so the copilot only retrieves tickets it can learn from.

**How the fix filter was built (`label_fixes.py`).** A first keyword rule looked fine on paper, but a
manual check of kept answers showed it let many non-fixes through (e.g. *"the PHP 8.0 update"* matched
"update"). So instead of guessing:
1. an LLM labelled a random sample of answers (*real fix* or not),
2. I hand-labelled a subset to check the LLM (agreement and Cohen's kappa),
3. the keyword rule and a TF-IDF + logistic-regression classifier were compared against those labels.

<!-- paste results/fix_filter_report.md here -->
| Filter | Precision | Recall | F1 | Kept |
|---|---|---|---|---|
| keyword rule | – | – | – | – |
| classifier (CV) | – | – | – | – | `data/sample_tickets.csv` is a small
synthetic file for testing the pipeline.

## Project structure
```
src/
  config.py               settings (dataset, models, queues, LLM, split)
  prepare_data.py         clean + split into knowledge base / test set
  retrievers.py           TF-IDF and embedding search engines (same interface)
  build_index.py          pre-compute embeddings
  search.py               command-line search demo
  evaluate.py             Week 1: category-level metrics
  generate_queries.py     Week 2: LLM-written eval queries + training pairs
  finetune_embeddings.py  Week 2: fine-tune with Sentence-Transformers
  evaluate_retrieval.py   Week 2: exact-ticket Recall@k / MRR, before vs after
  llm.py                  shared LLM client (Groq / Ollama / OpenAI)
  copilot.py              Weeks 4-6: RAG copilot with escalation + citation check
  tune_threshold.py       picks the escalation threshold from data
  label_fixes.py          LLM-labels answers (real fix or not), human review, trains the fix classifier
api/main.py               FastAPI: /health, /search, /ask
app/streamlit_app.py      web app (the live demo)
tests/                    pytest suite (fake LLM, sample data)
Dockerfile, docker-compose.yml
notebooks/
  week2_finetune_colab.ipynb   run Week 2 on a free GPU
results/                  saved metrics for every run
```

## Roadmap
- [x] Week 1 – data pipeline, TF-IDF + embedding baselines, evaluation
- [x] Week 2 – LLM-generated test set, fine-tuned embeddings
- [x] Weeks 4–6 – RAG answer generation, FastAPI + Streamlit, Docker, tests
- [ ] Deploy live demo on Hugging Face Spaces
- [ ] Weeks 7–10 – hallucination detector, semantic cache, LLM-as-a-judge, vLLM serving benchmark
