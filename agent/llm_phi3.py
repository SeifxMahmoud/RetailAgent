# agent/llm_phi3.py

from __future__ import annotations

import os
from typing import Optional

try:
    import ollama  # Local Ollama client, talks to http://localhost:11434
except ImportError:
    ollama = None  # type: ignore


def call_phi3(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    """
    Call a local Ollama model (phi-3 or any other) to generate text.

    - Requires the `ollama` Python package: `pip install ollama`
    - Requires the Ollama daemon running locally.
    - Model name is taken from OLLAMA_MODEL (default: 'phi3').

    Example:
        set OLLAMA_MODEL=phi3        # once you `ollama pull phi3`
        set USE_PHI3_SYNTH=1         # to enable LLM in synthesizer

    If ollama is not installed or not running, this will raise a RuntimeError
    and the caller should fall back to rule-based behavior.
    """
    if ollama is None:
        raise RuntimeError("ollama package is not installed. Please `pip install ollama`.")

    model_name = os.getenv("OLLAMA_MODEL", "phi3")  # can be 'phi3', 'llama3', etc.

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # Ollama chat API returns a dict like:
    # {'model': 'phi3', 'message': {'role': 'assistant', 'content': '...'}, ...}
    response = ollama.chat(
        model=model_name,
        messages=messages,
        options={"temperature": temperature},
    )
    return response["message"]["content"]
