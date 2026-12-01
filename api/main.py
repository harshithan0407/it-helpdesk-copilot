"""Weeks 4-6: REST API for the copilot (FastAPI).

Run (from the project root):
  uvicorn api.main:app --reload --port 8000
Then open http://localhost:8000/docs to try it in the browser.

Endpoints:
  GET  /health            is the service up, which model/mode is loaded
  GET  /search?q=...&k=5  similar past tickets only (no LLM)
  POST /ask               {"ticket": "...", "k": 4} -> drafted reply + sources, or escalation
"""
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from copilot import Copilot  # noqa: E402

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.perf_counter()
    state["copilot"] = Copilot()          # load data + model once, not per request
    state["load_seconds"] = round(time.perf_counter() - t0, 2)
    state["requests"] = 0
    yield
    state.clear()


app = FastAPI(title="IT Helpdesk Copilot", version="0.3.0", lifespan=lifespan)


class AskRequest(BaseModel):
    ticket: str = Field(..., min_length=5, max_length=4000, examples=["My VPN disconnects every 10 minutes at home"])
    k: int = Field(4, ge=1, le=10)


@app.get("/health")
def health():
    bot = state["copilot"]
    return {
        "status": "ok",
        "retriever": bot.model_name,
        "mode": "llm" if bot.use_llm else "extractive",
        "llm_model": bot.llm_model,
        "kb_tickets": len(bot.kb),
        "startup_seconds": state["load_seconds"],
        "requests_served": state["requests"],
    }


@app.get("/search")
def search(q: str = Query(..., min_length=3), k: int = Query(5, ge=1, le=20)):
    state["requests"] += 1
    return {"query": q, "results": [s.__dict__ for s in state["copilot"].retrieve(q, k)]}


@app.post("/ask")
def ask(req: AskRequest):
    state["requests"] += 1
    try:
        return state["copilot"].answer(req.ticket, req.k).to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"{type(e).__name__}: {e}")
