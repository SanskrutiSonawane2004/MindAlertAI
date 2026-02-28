"""
utils.py
--------
Helper functions for parsing and validating the LLM JSON response.
Enhanced with strict type checks including confidence_score validation.
"""

import json
import re
import logging

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
VALID_DISTRESS_LEVELS = {"Low", "Moderate", "High"}
REQUIRED_KEYS = {
    "emotional_category",
    "distress_level",
    "confidence_score",
    "explanation",
    "supportive_response",
}

# Distress level → progress bar value (0–100)
DISTRESS_LEVEL_SCORE: dict[str, int] = {
    "Low":      20,
    "Moderate": 50,
    "High":     85,
}


# ── Parsing ───────────────────────────────────────────────────────────────────

def parse_json_response(raw: str) -> dict:
    """
    Parses the LLM's raw string output into a Python dict.

    Tries a direct parse first; falls back to extracting the first
    JSON object found via regex (guards against accidental preamble text).

    Args:
        raw: The raw string content returned by the LLM.

    Returns:
        Parsed dict.

    Raises:
        ValueError: If no valid JSON can be extracted.
    """
    # Attempt 1 — direct parse
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    # Attempt 2 — extract first {...} block via regex
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    logger.error("JSON parse failed. Raw LLM output:\n%s", raw)
    raise ValueError(
        "Could not parse a valid JSON object from the LLM response. "
        f"Raw output (first 400 chars):\n{raw[:400]}"
    )


# ── Validation ────────────────────────────────────────────────────────────────

def validate_response(data: dict) -> list[str]:
    """
    Validates all required fields for presence, type, and value constraints.

    Checks:
    - All five required keys are present.
    - distress_level is one of: Low, Moderate, High.
    - confidence_score is numeric and within 0–100.

    Args:
        data: Parsed response dict.

    Returns:
        List of validation error strings. Empty list means fully valid.
    """
    errors: list[str] = []

    # ── Missing keys ──────────────────────────────────────────────────────────
    missing = REQUIRED_KEYS - data.keys()
    if missing:
        errors.append(f"Missing required fields: {', '.join(sorted(missing))}")

    # ── distress_level enum check ─────────────────────────────────────────────
    level = data.get("distress_level", "")
    if level not in VALID_DISTRESS_LEVELS:
        errors.append(
            f"Invalid distress_level '{level}'. Must be exactly one of: Low, Moderate, High."
        )

    # ── confidence_score type and range check ─────────────────────────────────
    score = data.get("confidence_score")
    if score is not None:
        if not isinstance(score, (int, float)):
            # Attempt coercion from string (model sometimes quotes it)
            try:
                data["confidence_score"] = int(str(score).replace("%", "").strip())
            except (ValueError, TypeError):
                errors.append(
                    f"confidence_score must be a number (0–100), got: '{score}'"
                )
        else:
            clamped = max(0, min(100, int(score)))
            if clamped != int(score):
                logger.warning("confidence_score %s out of range; clamped to %s", score, clamped)
            data["confidence_score"] = clamped

    if errors:
        logger.warning("Response validation errors: %s", errors)

    return errors


# ── Severity helpers ──────────────────────────────────────────────────────────

def severity_bar_value(data: dict) -> int:
    """
    Returns a 0–100 integer for the severity progress bar.

    Uses confidence_score directly if available and distress_level is High or
    Moderate; otherwise maps distress_level to a representative midpoint.

    Args:
        data: Validated response dict.

    Returns:
        Integer 0–100 for use with st.progress().
    """
    level  = data.get("distress_level", "Low")
    score  = data.get("confidence_score")

    try:
        score = int(score)
    except (TypeError, ValueError):
        score = None

    if level == "Low":
        # Cap at 33 even if confidence is high
        return min(score if score is not None else 20, 33)
    elif level == "Moderate":
        # Keep in 34–66 band
        base = score if score is not None else 50
        return max(34, min(base, 66))
    else:  # High
        # Keep in 67–100 band
        base = score if score is not None else 85
        return max(67, min(base, 100))


def input_preprocessing(text: str) -> tuple[str, str | None]:
    """
    Strips whitespace and validates minimum length.

    Args:
        text: Raw text from the user input widget.

    Returns:
        Tuple of (cleaned_text, error_message).
        error_message is None if the input is valid.
    """
    cleaned = text.strip()
    if len(cleaned) < 10:
        return cleaned, "Input is too short. Please enter at least 10 characters."
    return cleaned, None
