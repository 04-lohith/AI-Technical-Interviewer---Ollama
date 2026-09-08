"""
ollama_client.py

Reusable Ollama client abstraction.

Key design:
- Model is configurable via OLLAMA_MODEL env var (not hard-coded)
- Separate generate_response() and generate_json_response() functions
- JSON mode uses Ollama's native format="json" for reliable structured output
- Temperature is explicit — callers decide, not this module
"""

import json
import os
from typing import Any

import ollama

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:latest")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")


def get_client() -> ollama.Client:
    """Return a configured Ollama client."""
    return ollama.Client(host=OLLAMA_HOST)


# -------------------------------------------------------------------
# Core generation functions
# -------------------------------------------------------------------

def generate_response(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    model: str | None = None,
) -> str:
    """
    Send a chat request to Ollama and return the response as plain text.

    Args:
        system_prompt: Stable behavioral instructions (persona, rules, constraints).
        user_prompt:   Dynamic context for this specific call.
        temperature:   Sampling temperature. 0.0 = deterministic, 0.7 = creative.
        model:         Override the default model (OLLAMA_MODEL).
    """
    model = model or OLLAMA_MODEL
    client = get_client()

    try:
        response = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": temperature},
        )
        return response.message.content.strip()

    except ollama.ResponseError as e:
        raise RuntimeError(f"Ollama API error: {e}") from e
    except Exception as e:
        if "Connection refused" in str(e) or "connect" in str(e).lower():
            raise ConnectionError(
                "Cannot reach Ollama. Make sure `ollama serve` is running."
            ) from e
        raise RuntimeError(f"Unexpected Ollama error: {e}") from e


def generate_json_response(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    model: str | None = None,
    retries: int = 2,
) -> dict[str, Any]:
    """
    Send a chat request to Ollama and return parsed JSON.

    Uses Ollama native format="json" for reliability.
    Retries on JSON parse failures.
    """
    model = model or OLLAMA_MODEL
    client = get_client()
    raw = ""

    for attempt in range(retries + 1):
        try:
            response = client.chat(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": temperature},
                format="json",
            )
            raw = response.message.content.strip()
            return json.loads(raw)

        except json.JSONDecodeError as e:
            if attempt < retries:
                continue
            raise ValueError(
                f"Model returned invalid JSON after {retries + 1} attempts.\n"
                f"Parse error: {e}\n"
                f"Raw (truncated): {raw[:300]}"
            ) from e

        except ollama.ResponseError as e:
            raise RuntimeError(f"Ollama API error: {e}") from e
        except Exception as e:
            if "Connection refused" in str(e) or "connect" in str(e).lower():
                raise ConnectionError(
                    "Cannot reach Ollama. Make sure `ollama serve` is running."
                ) from e
            raise RuntimeError(f"Unexpected Ollama error: {e}") from e

    raise ValueError("generate_json_response: exhausted retries")


# -------------------------------------------------------------------
# Health check
# -------------------------------------------------------------------

def check_ollama_health() -> tuple[bool, str]:
    """
    Verify Ollama is reachable and the configured model exists.
    Returns (True, model_name) or (False, error_message).
    """
    try:
        client = get_client()
        models_response = client.list()
        available = [m.model for m in models_response.models]

        if OLLAMA_MODEL not in available:
            return False, (
                f"Model '{OLLAMA_MODEL}' not found.\n"
                f"Available: {available}\n"
                f"Pull with: ollama pull {OLLAMA_MODEL}"
            )

        return True, OLLAMA_MODEL

    except Exception as e:
        return False, f"Ollama unreachable: {e}"
