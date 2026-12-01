"""One place to create the LLM client, used by every script.

Works with any OpenAI-compatible API (Groq, Ollama, OpenAI). Settings come from
environment variables or the .env file in the project root (see .env.example).
"""
import os

import config


def load_env():
    try:
        from dotenv import load_dotenv
        load_dotenv(config.ROOT / ".env")
    except ImportError:
        pass


def llm_configured() -> bool:
    """True if the user has set up an LLM. Without one, the copilot still works in
    'extractive' mode: it shows the fix from the most similar past ticket."""
    load_env()
    return bool(os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_BASE_URL"))


def make_client(verbose=True):
    load_env()
    from openai import OpenAI

    base_url = os.getenv("LLM_BASE_URL") or None
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or "ollama"
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    if verbose:
        print(f"LLM: model={model} base_url={base_url or 'OpenAI default'}")
    return OpenAI(base_url=base_url, api_key=api_key), model
