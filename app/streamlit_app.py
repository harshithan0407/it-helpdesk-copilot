"""Weeks 4-6: web app for the copilot (Streamlit). This is your live demo.

Run (from the project root):
  streamlit run app/streamlit_app.py

By default it loads the copilot directly. To use the FastAPI backend instead
(e.g. with docker compose), set API_URL=http://localhost:8000
"""
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

API_URL = os.getenv("API_URL", "").rstrip("/")
EXAMPLES = [
    "My VPN keeps disconnecting every few minutes when I work from home.",
    "I got locked out of my account after typing the wrong password.",
    "Outlook stopped receiving new emails this morning.",
    "Can you recommend a good pizza place near the office?",  # should escalate
]

st.set_page_config(page_title="IT Helpdesk Copilot", page_icon="🛠️", layout="wide")


@st.cache_resource(show_spinner="Loading knowledge base and model ...")
def get_copilot():
    from copilot import Copilot
    return Copilot()


def ask(ticket: str, k: int) -> dict:
    if API_URL:
        import httpx
        r = httpx.post(f"{API_URL}/ask", json={"ticket": ticket, "k": k}, timeout=60)
        r.raise_for_status()
        return r.json()
    return get_copilot().answer(ticket, k).to_dict()


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("About")
    st.write("Drafts replies to IT tickets from past resolved tickets, cites its sources, "
             "and escalates to a human when nothing similar exists.")
    k = st.slider("Past tickets to use", 1, 8, 4)
    if not API_URL:
        bot = get_copilot()
        st.caption(f"Retriever: `{Path(bot.model_name).name}`")
        st.caption(f"Mode: **{'LLM' if bot.use_llm else 'extractive (no LLM)'}**")
        st.caption(f"Knowledge base: {len(bot.kb):,} tickets")
    else:
        st.caption(f"Backend: {API_URL}")

# ------------------------------------------------------------------ main
st.title("🛠️ IT Helpdesk Copilot")

if "ticket" not in st.session_state:
    st.session_state.ticket = ""
cols = st.columns(len(EXAMPLES))
for col, ex in zip(cols, EXAMPLES):
    if col.button(ex[:38] + "…", use_container_width=True):
        st.session_state.ticket = ex

ticket = st.text_area("Describe the problem", key="ticket", height=120,
                      placeholder="e.g. Teams crashes every time I join a meeting")

if st.button("Get suggested fix", type="primary", disabled=len(ticket.strip()) < 5):
    with st.spinner("Searching past tickets ..."):
        try:
            r = ask(ticket, k)
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    if r["status"] == "escalated":
        st.warning(f"**Escalated to a human agent.** {r['reason']}")
    else:
        st.success("Suggested reply")
        st.markdown(r["answer"])
        if r.get("reason"):
            st.info(r["reason"])
        if r.get("invalid_citations"):
            st.error(f"Check this answer: it cites tickets that were not retrieved {r['invalid_citations']}")

    m = st.columns(4)
    m[0].metric("Total time", f"{r['latency_ms'].get('total', 0):.0f} ms")
    m[1].metric("Best match", f"{r['sources'][0]['score']:.2f}" if r["sources"] else "–")
    m[2].metric("Tokens", sum(r["tokens"].values()) if r["tokens"] else "–")
    m[3].metric("Mode", r["mode"])

    st.subheader("Past tickets used")
    for s in r["sources"]:
        mark = "✅ cited" if s["ticket_id"] in r.get("cited", []) else ""
        with st.expander(f"{s['ticket_id']} · similarity {s['score']:.2f} · {s['queue']} {mark}"):
            st.markdown(f"**Problem:** {s['problem']}")
            st.markdown(f"**Fix:** {s['fix']}")
