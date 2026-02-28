"""
llm_handler.py
--------------
Handles all Groq API communication using the official Groq Python SDK.

New in v2:
- Accepts model, temperature, and max_tokens as parameters.
- In-memory response cache keyed by (input, model, temperature) to
  avoid duplicate API calls within a session.
"""

import os
import logging
from groq import Groq, APIConnectionError, APIStatusError, AuthenticationError
from dotenv import load_dotenv

from prompt_template import build_prompt

# Load .env at import time
load_dotenv()

logger = logging.getLogger(__name__)

# ── Available models ──────────────────────────────────────────────────────────
AVAILABLE_MODELS: dict[str, str] = {
    "LLaMA 3.3 · 70B Versatile (default)": "llama-3.3-70b-versatile",
    "LLaMA 3.1 · 8B Instant":              "llama-3.1-8b-instant",
    "Gemma 2 · 9B":                         "gemma2-9b-it",
    "Mixtral · 8×7B":                       "mixtral-8x7b-32768",
}

DEFAULT_MODEL       = "llama-3.3-70b-versatile"
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_TOKENS  = 400

# ── In-memory cache ───────────────────────────────────────────────────────────
# Key: (user_text, model, temperature)  →  Value: raw response string
_response_cache: dict[tuple, str] = {}


def get_distress_analysis(
    user_text: str,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> str:
    """
    Sends user text to the Groq LLM via the official SDK and returns
    the raw assistant message content (expected to be a JSON string).

    Results are cached in-memory by (text, model, temperature) to
    prevent duplicate API calls for identical inputs within a session.

    Args:
        user_text:   The pre-validated paragraph from the Streamlit UI.
        model:       Groq model identifier string.
        temperature: Sampling temperature (0.0–1.0).
        max_tokens:  Maximum tokens in the response.

    Returns:
        The assistant's message content as a raw string.

    Raises:
        EnvironmentError: If GROQ_API_KEY is missing or empty.
        ConnectionError:  If a network-level error occurs.
        ValueError:       If the API returns an error or unexpected structure.
    """
    # ── 1. Validate API key ──────────────────────────────────────────────────
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is not set. Please add your key to the .env file and restart."
        )

    # ── 2. Check cache ───────────────────────────────────────────────────────
    cache_key = (user_text.strip(), model, round(temperature, 2))
    if cache_key in _response_cache:
        logger.info("Cache hit for input (model=%s, temp=%.2f)", model, temperature)
        return _response_cache[cache_key]

    # ── 3. Build prompt ──────────────────────────────────────────────────────
    prompt = build_prompt(user_text)
    logger.info("Calling Groq API — model=%s, temp=%.2f, max_tokens=%d", model, temperature, max_tokens)

    # ── 4. Call Groq SDK ─────────────────────────────────────────────────────
    try:
        client = Groq(api_key=api_key)

        chat_completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )

    except AuthenticationError as exc:
        logger.error("Groq authentication failed: %s", exc)
        raise ValueError(
            "Authentication failed. Your GROQ_API_KEY is invalid or expired. "
            "Please check the .env file."
        )
    except APIConnectionError as exc:
        logger.error("Groq connection error: %s", exc)
        raise ConnectionError(
            "Network error: Unable to reach the Groq API. "
            "Check your internet connection."
        )
    except APIStatusError as exc:
        logger.error("Groq API status error %s: %s", exc.status_code, exc.message)
        raise ValueError(
            f"Groq API returned an error (HTTP {exc.status_code}): {exc.message}"
        )

    # ── 5. Extract content ───────────────────────────────────────────────────
    try:
        content: str = chat_completion.choices[0].message.content
    except (IndexError, AttributeError) as exc:
        logger.error("Unexpected Groq SDK response structure: %s", exc)
        raise ValueError("Unexpected response structure received from the Groq SDK.")

    # ── 6. Store in cache ────────────────────────────────────────────────────
    _response_cache[cache_key] = content
    logger.info("Response cached (cache size: %d)", len(_response_cache))

    return content
