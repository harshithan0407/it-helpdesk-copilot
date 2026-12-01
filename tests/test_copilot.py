"""Run with:  pytest -q   (from the project root)"""
from types import SimpleNamespace

import pytest

from copilot import Copilot


class FakeLLM:
    """Stands in for the OpenAI client. Returns whatever text we tell it to."""

    def __init__(self, reply="", fail=False):
        self.reply, self.fail, self.last_messages = reply, fail, None
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, temperature):
        if self.fail:
            raise ConnectionError("LLM down")
        self.last_messages = messages
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))],
            usage=SimpleNamespace(prompt_tokens=300, completion_tokens=50),
        )


def bot_with(reply="", fail=False):
    fake = FakeLLM(reply, fail)
    return Copilot("tfidf", use_llm=True, llm_client=(fake, "fake-model")), fake


def test_retrieval_finds_relevant_ticket():
    bot = Copilot("tfidf", use_llm=False)
    sources = bot.retrieve("VPN keeps disconnecting when working from home", k=3)
    assert len(sources) == 3
    assert "vpn" in sources[0].problem.lower()
    assert sources[0].score >= sources[1].score >= sources[2].score


def test_extractive_mode_answers_with_citation():
    bot = Copilot("tfidf", use_llm=False)
    r = bot.answer("My VPN connection drops every few minutes at home")
    assert r.status == "answered" and r.mode == "extractive"
    assert r.cited == [r.sources[0].ticket_id]
    assert r.sources[0].ticket_id in r.answer


def test_unrelated_question_is_escalated():
    bot = Copilot("tfidf", use_llm=False)
    r = bot.answer("What is a good pizza restaurant near the station?")
    assert r.status == "escalated"
    assert "similar" in r.reason


def test_too_short_ticket_is_escalated():
    assert Copilot("tfidf", use_llm=False).answer("hi").status == "escalated"


def test_llm_answer_citations_are_checked():
    bot, _ = bot_with()
    good_id = bot.retrieve("VPN keeps disconnecting at home")[0].ticket_id
    bot.client.reply = f"1. Update the VPN client [{good_id}]\n2. Reboot [T99999]"
    r = bot.answer("VPN keeps disconnecting at home")
    assert r.status == "answered" and r.mode == "llm"
    assert r.cited == [good_id, "T99999"]
    assert r.invalid_citations == ["T99999"]       # invented citation is flagged
    assert r.tokens == {"in": 300, "out": 50}


def test_llm_can_escalate():
    bot, _ = bot_with("ESCALATE: none of the past tickets cover printers in Paris.")
    r = bot.answer("VPN keeps disconnecting at home")
    assert r.status == "escalated"
    assert "printers" in r.reason


def test_prompt_contains_retrieved_tickets():
    bot, fake = bot_with("Try this [T00001]")
    r = bot.answer("Outlook has stopped syncing new emails")
    prompt = fake.last_messages[-1]["content"]
    assert all(s.ticket_id in prompt for s in r.sources)


def test_llm_failure_falls_back_to_extractive():
    bot, _ = bot_with(fail=True)
    r = bot.answer("VPN keeps disconnecting at home")
    assert r.status == "answered" and r.mode == "extractive"
    assert "LLM unavailable" in r.reason


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def test_api_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["kb_tickets"] > 0


def test_api_ask_and_search(client):
    r = client.post("/ask", json={"ticket": "I forgot my password and I'm locked out", "k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in {"answered", "escalated"} and len(body["sources"]) == 3
    s = client.get("/search", params={"q": "printer offline", "k": 2}).json()
    assert len(s["results"]) == 2


def test_api_rejects_empty_ticket(client):
    assert client.post("/ask", json={"ticket": ""}).status_code == 422
