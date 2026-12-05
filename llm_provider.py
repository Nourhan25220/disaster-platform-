"""Configurable LLM provider (Gemini or OpenAI) via environment variables. Keys are never hardcoded or logged."""
from __future__ import annotations

import os

import requests

import config


def _keys():
    # read at call time so a key set in the UI/session or .env is picked up
    return os.getenv("GEMINI_API_KEY", config.GEMINI_API_KEY), os.getenv("OPENAI_API_KEY", config.OPENAI_API_KEY)


def active_provider() -> str | None:
    """Return 'gemini', 'openai' or None (retrieval-only mode)."""
    gem, oai = _keys()
    choice = os.getenv("LLM_PROVIDER", config.LLM_PROVIDER).lower()
    if choice == "none":
        return None
    if choice == "gemini":
        return "gemini" if gem else None
    if choice == "openai":
        return "openai" if oai else None
    return "gemini" if gem else ("openai" if oai else None)


class LLMError(Exception):
    pass


def generate(system: str, prompt: str, timeout: int = 60) -> tuple[str, str]:
    """Return (answer, provider_label). Raises LLMError with a safe message (never includes the key)."""
    provider = active_provider()
    gem, oai = _keys()
    try:
        if provider == "gemini":
            model = os.getenv("GEMINI_MODEL", config.GEMINI_MODEL)
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": gem, "Content-Type": "application/json"},
                json={"system_instruction": {"parts": [{"text": system}]},
                      "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                      "generationConfig": {"temperature": 0.1}},
                timeout=timeout)
            if r.status_code != 200:
                raise LLMError(f"Gemini API returned HTTP {r.status_code}. Check GEMINI_API_KEY / GEMINI_MODEL.")
            parts = r.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip(), f"Gemini ({model})"
        if provider == "openai":
            model = os.getenv("OPENAI_MODEL", config.OPENAI_MODEL)
            r = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {oai}"},
                json={"model": model, "temperature": 0.1,
                      "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]},
                timeout=timeout)
            if r.status_code != 200:
                raise LLMError(f"OpenAI API returned HTTP {r.status_code}. Check OPENAI_API_KEY / OPENAI_MODEL.")
            return r.json()["choices"][0]["message"]["content"].strip(), f"OpenAI ({model})"
    except requests.RequestException:
        raise LLMError("Could not reach the LLM service (network error or timeout).")
    except (KeyError, IndexError, ValueError):
        raise LLMError("The LLM service returned an unexpected response.")
    raise LLMError("No API key configured.")
