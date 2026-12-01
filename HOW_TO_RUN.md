# How to run everything, step by step

Run every command from the **project folder** (`it-helpdesk-copilot`), with the virtual
environment switched on (you should see `(.venv)` at the start of the line).

---

## 0. One-time setup

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows
source .venv/bin/activate          # Mac / Linux
pip install -r requirements.txt
```

Copy `.env.example` to a new file called `.env` and paste your **Groq** key into it
(free: https://console.groq.com). Without a key everything still runs, but the copilot
shows the closest past fix instead of writing a new reply.

---

## 1. Get the data (Week 1)

```bash
python src/prepare_data.py
```
Downloads the tickets, keeps the English IT ones, and splits them into
`data/processed/kb.csv` (past tickets) and `data/processed/test.csv` (test tickets).

**Check:** it prints "Tickets per queue". If it says "No rows left", edit `IT_QUEUES`
in `src/config.py` to match the queue names it printed, then run it again.

```bash
python src/build_index.py
python src/search.py "VPN keeps disconnecting when working from home"
python src/evaluate.py
```

---

## 1b. Find the answers that contain a real fix (LLM labelling + classifier)

Most answers in this dataset only ask for more details. These 3 commands measure that properly
and train a filter (needs your `.env` LLM key; about 60 LLM calls):

```bash
python src/label_fixes.py label --n 600     # LLM labels 600 random answers: real fix or not
python src/label_fixes.py review --n 30     # YOU label 30 of them (y/n) to check the LLM
python src/label_fixes.py train             # compares keyword rule vs classifier, saves the classifier
python src/prepare_data.py                  # now uses the classifier automatically
python src/build_index.py
```
`train` prints a table (precision / recall / F1) and saves `results/fix_filter_report.md` for your README.

---

## 2. Fine-tune (Week 2): easiest on Google Colab
Open `notebooks/week2_finetune_colab.ipynb` in Colab → Runtime → **T4 GPU** → run the cells.
At the end, download the `models/bge-small-it-helpdesk` folder into your project's `models/`
folder (or push it to Hugging Face). The copilot uses it automatically if it's there.
You can skip this step at first; the copilot falls back to the normal model.

---

## 3. The copilot (Weeks 4-6)

**a) Try it in the terminal**
```bash
python src/copilot.py "My VPN drops every 10 minutes when I work from home"
python src/copilot.py "Can you recommend a pizza place?"      # should ESCALATE
```

**b) Pick the escalation threshold from your data**
```bash
python src/tune_threshold.py
```
Add the line it recommends to `.env` (for example `MIN_SIMILARITY_EMBEDDING=0.6`).

**c) Run the tests**
```bash
pytest -q
```
All tests should pass. They use the sample file and a fake LLM, so they're free and offline.

**d) Start the API**
```bash
uvicorn api.main:app --reload --port 8000
```
Open http://localhost:8000/docs → `POST /ask` → **Try it out**.

**e) Start the web app** (in a second terminal, venv on)
```bash
streamlit run app/streamlit_app.py
```
Opens http://localhost:8501. This is your demo.

**f) Docker (optional, install Docker Desktop first)**
```bash
docker compose up --build
```
Web app: http://localhost:7860 · API: http://localhost:8000/docs

---

## 4. Put the demo online (free): Hugging Face Spaces
1. huggingface.co → **New Space** → SDK: **Docker** → blank template.
2. Upload the project files, **including** `data/processed/` and (if you have it) `models/`.
   Do NOT upload `.env` or `.venv`.
3. Space → Settings → **Variables and secrets** → add `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`.
4. Wait for the build (~5-10 min). Put the Space link at the top of your README and CV.

---

## If something goes wrong
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | venv not switched on, or run `pip install -r requirements.txt` again |
| `FileNotFoundError: kb.csv` | run `python src/prepare_data.py` first |
| Everything gets escalated | threshold too high → run `python src/tune_threshold.py` |
| Off-topic questions get answered | threshold too low → same fix |
| `401` / `invalid api key` | check `LLM_API_KEY` in `.env` (no quotes, no spaces) |
| `429` rate limit | free-tier limit; wait a minute (the copilot falls back to the closest past fix) |
