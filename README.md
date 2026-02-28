# 🧠 Early Emotional Distress Detection through AI Chat Support

> **v2** — Enhanced academic prototype demonstrating LLM integration with Groq, structured prompt engineering, response caching, and a multi-panel Streamlit UI.

---

## 📁 Project Structure

```
AI-Project/
├── app.py               # Streamlit UI (sidebar, history, severity meter)
├── llm_handler.py       # Groq API integration + in-memory caching
├── prompt_template.py   # Structured 5-key JSON prompt builder
├── utils.py             # JSON parsing, type validation, severity helpers
├── requirements.txt     # Python dependencies
├── .env                 # API key storage (never commit this)
└── README.md            # This file
```

---

## 🚀 How to Run

### Prerequisites
- Python **3.10+**
- Free Groq API key → [console.groq.com/keys](https://console.groq.com/keys)

### Setup
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your key to .env
echo GROQ_API_KEY=gsk_your_key_here > .env

# 3. Launch
python -m streamlit run app.py
```

Open **http://localhost:8501**

---

## 📂 File-by-File Explanation

### `app.py` — Streamlit User Interface (v2)

The application entry point. Handles all user interaction and result rendering.

**Layout:** Wide two-column layout — left column for analysis, right column for session history.

**Sidebar controls:**
| Control | Description |
|---|---|
| Model selector | Dropdown to choose from 4 Groq-supported models |
| Temperature slider | 0.0–1.0 — controls response creativity/determinism |
| Max tokens slider | 100–800 — controls response length |
| Raw JSON toggle | Show/hide the raw API response |
| Clear History | Wipes the session history |

**Main analysis flow:**
1. User enters text → `input_preprocessing()` trims whitespace, rejects input < 10 chars
2. Calls `get_distress_analysis()` with the selected model and parameters
3. Passes raw response through `parse_json_response()` and `validate_response()`
4. Renders five result components:
   - **Emotional Category** — with inline Confidence badge
   - **Distress Level** — `st.success` / `st.warning` / `st.error` per severity
   - **Severity Meter** — horizontal `st.progress` bar (0–100)
   - **Explanation** — two-sentence analysis
   - **Supportive Response** — warm empathetic message
5. If distress is **High**, shows a red safety banner advising the user to seek help
6. Every result is saved to `st.session_state.history` and shown in the history panel

**Error handling:** All exceptions are caught by class (`EnvironmentError`, `ConnectionError`, `ValueError`) and rendered as structured Streamlit messages — technical details go to `logging` (console only).

---

### `llm_handler.py` — Groq API Integration (v2)

**AVAILABLE_MODELS registry:**
```python
{
    "LLaMA 3.3 · 70B Versatile (default)": "llama-3.3-70b-versatile",
    "LLaMA 3.1 · 8B Instant":              "llama-3.1-8b-instant",
    "Gemma 2 · 9B":                         "gemma2-9b-it",
    "Mixtral · 8×7B":                       "mixtral-8x7b-32768",
}
```

**`get_distress_analysis(user_text, model, temperature, max_tokens)`**

1. Loads `GROQ_API_KEY` from `.env` via `python-dotenv`
2. Checks the in-memory `_response_cache` dict keyed by `(text, model, temperature)` — returns immediately on a cache hit (no API call)
3. Calls `build_prompt()` to construct the full prompt
4. Sends the request via the official Groq Python SDK
5. Stores the result in cache before returning

**Exception mapping:**

| SDK Exception | Python Exception raised | UI message |
|---|---|---|
| `AuthenticationError` | `ValueError` | Invalid API key |
| `APIConnectionError` | `ConnectionError` | Network failure |
| `APIStatusError` | `ValueError` | HTTP error code + message |

---

### `prompt_template.py` — Structured Prompt Builder (v2)

**`build_prompt(user_text) → str`**

Injects the user's paragraph into a template that instructs the LLM with a role, task, JSON schema, and strict rules.

**Complete Prompt Structure:**

```
Role:
  "You are a compassionate emotional support assistant trained to detect
   early signs of emotional distress in written text."

Task:
  "Analyse the following paragraph and respond ONLY with a valid JSON object.
   Do NOT include any explanation, markdown, code fences, or text outside the JSON."

Required JSON Schema (5 keys):
{
  "emotional_category": "<dominant emotion>",
  "distress_level":     "<Low | Moderate | High>",
  "confidence_score":   <integer 0–100, NO quotes>,
  "explanation":        "<exactly two concise sentences>",
  "supportive_response":"<two to three empathetic sentences>"
}

Strict Rules (enforced in the prompt):
  1. distress_level MUST be exactly one of: Low, Moderate, High
  2. confidence_score MUST be a plain integer — no quotes, no percent sign
  3. No keys other than the five defined above
  4. No markdown code fences or wrapping text
  5. supportive_response must be warm and non-clinical
  6. explanation must be exactly two sentences

User Input (injected):
  """
  <user_text>
  """
```

---

### `utils.py` — Parsing, Validation & Helpers (v2)

| Function | Purpose |
|---|---|
| `parse_json_response(raw)` | Direct `json.loads()` first; falls back to regex `{...}` extraction |
| `validate_response(data)` | Checks all 5 keys present; validates `distress_level` enum; validates `confidence_score` is numeric (0–100), coerces string-quoted scores |
| `severity_bar_value(data)` | Returns 0–100 integer for `st.progress()`, band-clamped per level (Low: 0–33 · Moderate: 34–66 · High: 67–100) |
| `input_preprocessing(text)` | Strips whitespace; returns error string if input < 10 characters |

---

### `requirements.txt`

| Package | Version | Purpose |
|---|---|---|
| `streamlit` | `1.35.0` | Web UI framework |
| `groq` | `>=1.0.0` | Official Groq Python SDK |
| `requests` | `2.31.0` | HTTP (used by Groq SDK internally) |
| `python-dotenv` | `1.0.1` | Loads `GROQ_API_KEY` from `.env` |
| `colorama` | `0.4.6` | Terminal colour output (dev) |

> No new dependencies were added in v2 — all new features use Python stdlib (`logging`, `json`, `re`) and `st.session_state`.

---

### `.env`
```
GROQ_API_KEY=gsk_your_key_here
```
> ⚠️ Never commit this file. Add `.env` to `.gitignore`.

---

## 🤖 Model Details

| Property | Value |
|---|---|
| **Default Model** | `llama-3.3-70b-versatile` |
| **Other Options** | `llama-3.1-8b-instant`, `gemma2-9b-it`, `mixtral-8x7b-32768` |
| **Provider** | [Groq Cloud](https://groq.com) (free tier) |
| **Default Temperature** | `0.3` (deterministic JSON output) |
| **Default Max Tokens** | `400` |

---

## 🔄 Application Data Flow (v2)

```
User enters text → app.py
        │
        ▼
input_preprocessing()      [utils.py]
  - strip whitespace
  - reject < 10 chars
        │
        ▼
get_distress_analysis()    [llm_handler.py]
  - check _response_cache (cache hit? return immediately)
  - build_prompt()         [prompt_template.py]
  - Groq SDK API call
  - store result in cache
        │
        ▼
parse_json_response()      [utils.py]
  - direct json.loads()
  - regex fallback
        │
        ▼
validate_response()        [utils.py]
  - 5 required keys
  - distress_level enum
  - confidence_score type + range
        │
        ▼
severity_bar_value()       [utils.py]
  - maps level + confidence → 0–100
        │
        ▼
app.py renders results:
  - Emotional category + confidence badge
  - Distress level badge (success/warning/error)
  - Severity progress bar
  - Explanation + Supportive response
  - High distress safety banner (conditional)
  - Raw JSON expander (sidebar toggle)
  - Saves entry to st.session_state.history
```

---

## 🛡️ Error Handling (v2)

| Scenario | Caught in | Log level | UI message |
|---|---|---|---|
| Input < 10 chars | `app.py` | WARNING | Input validation warning |
| Missing API key | `llm_handler.py` | ERROR | Configuration error |
| Invalid/expired key | `llm_handler.py` | ERROR | Authentication error |
| Network timeout | `llm_handler.py` | ERROR | Network error |
| HTTP API error | `llm_handler.py` | ERROR | Error code + details |
| Non-JSON response | `utils.py` + `app.py` | ERROR | Parse error + raw output |
| Missing/wrong fields | `utils.py` | WARNING | Partial result warning |

All technical details are printed to the console via Python `logging` — the Streamlit UI only shows friendly user-facing messages.

---

## ✨ What's New in v2

| # | Feature |
|---|---|
| 1 | `confidence_score` (0–100%) in prompt schema and results |
| 2 | In-memory response cache in `llm_handler.py` |
| 3 | Model selection dropdown (4 Groq free-tier models) |
| 4 | Sidebar with model, temperature, max tokens, raw JSON toggle |
| 5 | Input preprocessing — trim + min-length validation |
| 6 | Structured error messages + console logging |
| 7 | Severity meter — `st.progress` bar mapped from confidence + level |
| 8 | Conversation history panel via `st.session_state` |
| 9 | Type-strict JSON validation (confidence numeric, level enum) |
| 10 | Updated README documenting all new features |

---

## 📌 Academic Notes

- **No database** — all history is in-memory, cleared on page refresh
- **No authentication** — local academic prototype
- **No ML training** — relies entirely on zero-shot prompting
- **Modular architecture** — UI, API, prompt, and utilities are fully separated
- **Python 3.10+ required** — uses `list[str]` and `dict[str, str]` type hints
