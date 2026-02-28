"""
prompt_template.py
------------------
Builds the structured prompt sent to the Groq LLM.
Now includes confidence_score in the required JSON schema.
"""


def build_prompt(user_text: str) -> str:
    """
    Constructs a prompt that instructs the LLM to analyse the given text
    and return a strict JSON object with five defined keys.

    Args:
        user_text: Raw paragraph entered by the user (pre-validated by app.py).

    Returns:
        Formatted prompt string ready for the LLM API.
    """
    return f"""You are a compassionate emotional support assistant trained to detect early signs of emotional distress in written text.

Analyse the following paragraph and respond ONLY with a valid JSON object. Do NOT include any explanation, markdown, code fences, or text outside the JSON.

The JSON must use exactly these five keys:
{{
  "emotional_category": "<single dominant emotion, e.g. Anxiety, Sadness, Loneliness, Anger, Hopelessness, Fear, Neutral>",
  "distress_level": "<exactly one of: Low, Moderate, High>",
  "confidence_score": <integer between 0 and 100 representing how confident you are in this assessment>,
  "explanation": "<two concise sentences describing the emotional state detected in the text>",
  "supportive_response": "<two to three warm, empathetic sentences directed at the person>"
}}

Strict rules:
- distress_level MUST be exactly one of: Low, Moderate, High.
- confidence_score MUST be a plain integer (no quotes, no percent sign) between 0 and 100.
- Do not include any keys other than the five listed above.
- Do not wrap the JSON in code fences or markdown.
- The supportive_response must be empathetic and non-clinical.
- explanation must be exactly two sentences.

Paragraph to analyse:
\"\"\"
{user_text.strip()}
\"\"\"
"""
