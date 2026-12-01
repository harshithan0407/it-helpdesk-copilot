"""Weeks 4-6: the copilot itself (Retrieval-Augmented Generation).

  new ticket -> retrieve similar past tickets -> LLM drafts a fix that cites them
                         |                                   |
               too dissimilar? -> escalate        cites a ticket it wasn't given? -> flagged

Two modes:
  llm         an LLM writes the answer (needs .env, see .env.example)
  extractive  no LLM: returns the fix from the most similar past ticket (free, instant)

Usage from the command line:
  python src/copilot.py "my vpn keeps disconnecting at home"
"""
import argparse
import re
import time
from dataclasses import asdict, dataclass, field

import pandas as pd

import config
from llm import llm_configured, make_client
from search import load_retriever

SYSTEM_PROMPT = """You are an IT helpdesk assistant. You draft replies to new support tickets.

Use ONLY the past resolved tickets provided. Do not invent steps, settings, versions or links.
- Write a short, friendly reply with numbered steps if there is more than one step.
- After each step, cite the past ticket it came from in square brackets, e.g. [T00042].
- If none of the past tickets solve this problem, reply with exactly:
  ESCALATE: <one sentence saying why>"""

USER_TEMPLATE = """NEW TICKET:
{ticket}

PAST RESOLVED TICKETS:
{context}

Draft the reply."""

CITATION_RE = re.compile(r"\[(T\d{5})\]")


@dataclass
class Source:
    ticket_id: str
    score: float
    queue: str
    problem: str
    fix: str


@dataclass
class CopilotResponse:
    status: str                      # "answered" or "escalated"
    answer: str
    mode: str                        # "llm" or "extractive"
    reason: str = ""
    sources: list[Source] = field(default_factory=list)
    cited: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)  # cited IDs that were NOT in the sources
    latency_ms: dict = field(default_factory=dict)
    tokens: dict = field(default_factory=dict)
    cost_usd: float = 0.0

    def to_dict(self):
        return asdict(self)


class Copilot:
    def __init__(self, retriever_method=config.RETRIEVER, model_name=None, use_llm=None, llm_client=None):
        self.kb = pd.read_csv(config.DATA_PROCESSED / "kb.csv")
        if model_name is None:  # prefer your fine-tuned model if it exists
            model_name = str(config.FINETUNED_MODEL) if config.FINETUNED_MODEL.exists() else config.EMBEDDING_MODEL
        self.retriever_method = retriever_method
        self.model_name = model_name if retriever_method == "embedding" else "tfidf"
        self.retriever = load_retriever(retriever_method, self.kb, model_name)
        self.min_similarity = config.MIN_SIMILARITY[retriever_method]

        self.use_llm = llm_configured() if use_llm is None else use_llm
        self.client, self.llm_model = (None, None)
        if llm_client is not None:
            self.client, self.llm_model = llm_client
        elif self.use_llm:
            self.client, self.llm_model = make_client(verbose=False)

    # ------------------------------------------------------------ retrieval
    def retrieve(self, ticket: str, k: int = config.TOP_K) -> list[Source]:
        sources = []
        for i, score in self.retriever.search(ticket, k):
            row = self.kb.iloc[i]
            sources.append(Source(row["ticket_id"], round(float(score), 4), row["queue"], row["text"], row["answer"]))
        return sources

    # ------------------------------------------------------------ main entry point
    def answer(self, ticket: str, k: int = config.TOP_K) -> CopilotResponse:
        ticket = (ticket or "").strip()
        if len(ticket) < 5:
            return CopilotResponse("escalated", "", "none", reason="Ticket text is too short to understand.")

        t0 = time.perf_counter()
        sources = self.retrieve(ticket, k)
        t_retrieval = (time.perf_counter() - t0) * 1000

        best = sources[0].score if sources else 0.0
        if best < self.min_similarity:
            return CopilotResponse(
                "escalated", "", "llm" if self.use_llm else "extractive",
                reason=f"No similar past ticket (best similarity {best:.2f} < {self.min_similarity}).",
                sources=sources, latency_ms={"retrieval": round(t_retrieval, 1), "total": round(t_retrieval, 1)},
            )

        if not self.use_llm:
            top = sources[0]
            text = f"{top.fix} [{top.ticket_id}]"
            return CopilotResponse(
                "answered", text, "extractive", sources=sources, cited=[top.ticket_id],
                latency_ms={"retrieval": round(t_retrieval, 1), "total": round(t_retrieval, 1)},
            )

        return self._generate(ticket, sources, t_retrieval)

    # ------------------------------------------------------------ LLM generation
    def _generate(self, ticket, sources, t_retrieval) -> CopilotResponse:
        context = "\n\n".join(
            f"[{s.ticket_id}] (similarity {s.score:.2f})\nProblem: {s.problem[:800]}\nFix: {s.fix[:800]}" for s in sources
        )
        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TEMPLATE.format(ticket=ticket[:2000], context=context)},
                ],
                temperature=0.2,
            )
        except Exception as e:  # LLM down / rate limited -> fall back instead of crashing
            top = sources[0]
            return CopilotResponse(
                "answered", f"{top.fix} [{top.ticket_id}]", "extractive",
                reason=f"LLM unavailable ({type(e).__name__}), showing the closest past fix.",
                sources=sources, cited=[top.ticket_id],
                latency_ms={"retrieval": round(t_retrieval, 1), "total": round(t_retrieval, 1)},
            )
        t_gen = (time.perf_counter() - t0) * 1000
        text = (resp.choices[0].message.content or "").strip()

        usage = getattr(resp, "usage", None)
        tin, tout = (getattr(usage, "prompt_tokens", 0) or 0), (getattr(usage, "completion_tokens", 0) or 0)
        cost = tin / 1e6 * config.LLM_PRICE_IN + tout / 1e6 * config.LLM_PRICE_OUT
        latency = {"retrieval": round(t_retrieval, 1), "generation": round(t_gen, 1), "total": round(t_retrieval + t_gen, 1)}

        if text.upper().startswith("ESCALATE"):
            return CopilotResponse("escalated", "", "llm", reason=text.split(":", 1)[-1].strip(),
                                   sources=sources, latency_ms=latency, tokens={"in": tin, "out": tout}, cost_usd=cost)

        given = {s.ticket_id for s in sources}
        cited = list(dict.fromkeys(CITATION_RE.findall(text)))
        return CopilotResponse(
            "answered", text, "llm", sources=sources, cited=cited,
            invalid_citations=[c for c in cited if c not in given],
            latency_ms=latency, tokens={"in": tin, "out": tout}, cost_usd=round(cost, 6),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ticket")
    parser.add_argument("--retriever", choices=["embedding", "tfidf"], default=config.RETRIEVER)
    parser.add_argument("--no-llm", action="store_true", help="extractive mode, no API calls")
    args = parser.parse_args()

    bot = Copilot(args.retriever, use_llm=False if args.no_llm else None)
    r = bot.answer(args.ticket)
    print(f"\nSTATUS: {r.status.upper()}  (mode: {r.mode}, retriever: {bot.model_name})")
    if r.reason:
        print(f"REASON: {r.reason}")
    if r.answer:
        print(f"\n{r.answer}\n")
    if r.invalid_citations:
        print(f"WARNING: cited tickets that were not retrieved: {r.invalid_citations}")
    print("Sources:")
    for s in r.sources:
        print(f"  {s.ticket_id}  {s.score:.2f}  [{s.queue}]  {s.problem[:80]}")
    print(f"Latency: {r.latency_ms}  Tokens: {r.tokens or '-'}  Cost: ${r.cost_usd:.5f}")


if __name__ == "__main__":
    main()
