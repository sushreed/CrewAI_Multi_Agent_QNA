"""
LLM configuration — OpenRouter through CrewAI's LLM class.

Originally the notebook prompted for the key with `getpass()` at runtime.
Here we read it from the environment (.env file) instead, since a .py
project isn't interactive like a notebook cell.
"""

import os
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()


def get_llm() -> Any:
    """Build the shared LLM instance used by every agent in this project."""

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Language model access is required.")

    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_API_BASE"] = "https://openrouter.ai/api/v1"

    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "gpt-4o-mini"),
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "150")),
        verbose=False,
    )
