"""
app.py
------
Enhanced Streamlit UI — v2
New features: sidebar controls, conversation history, severity bar,
structured error reporting, input preprocessing, raw JSON toggle.

Run with:  python -m streamlit run app.py
"""

import logging
import streamlit as st

from llm_handler import get_distress_analysis, AVAILABLE_MODELS, DEFAULT_MODEL
from utils import (
    parse_json_response,
    validate_response,
    severity_bar_value,
    input_preprocessing,
)

# ── Logging setup (detailed errors → console, friendly messages → UI) ─────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Early Emotional Distress Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Hero banner */
    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #0f3460 100%);
        padding: 2rem 2rem 1.6rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 1.4rem;
        box-shadow: 0 6px 24px rgba(0,0,0,0.18);
    }
    .hero h1 { color: #e8eaff; font-size: 1.55rem; font-weight: 700; margin: 0 0 0.3rem; }
    .hero p  { color: #9ba4cc; font-size: 0.88rem; margin: 0; }

    /* Result label */
    .label {
        font-size: 0.73rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.08em;
        color: #6b7280; margin-bottom: 0.2rem;
    }

    /* Result card */
    .value-box {
        background: #f5f6ff; border-left: 4px solid #5c6bc0;
        border-radius: 8px; padding: 0.8rem 1rem;
        margin-bottom: 0.9rem; color: #1f2937;
        font-size: 0.95rem; line-height: 1.6;
    }

    /* High distress safety banner */
    .safety-banner {
        background: #fff3f3; border: 1px solid #fca5a5;
        border-radius: 10px; padding: 0.9rem 1.2rem;
        margin-top: 0.4rem; color: #7f1d1d; font-size: 0.93rem;
    }

    /* History card */
    .history-card {
        background: #ffffff; border: 1px solid #e5e7eb;
        border-radius: 12px; padding: 1rem 1.2rem;
        margin-bottom: 0.8rem; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .history-card h4 { margin: 0 0 0.4rem; font-size: 0.88rem; color: #374151; }
    .history-meta { font-size: 0.78rem; color: #9ca3af; margin-top: 0.5rem; }

    /* Confidence badge */
    .conf-badge {
        display: inline-block; padding: 0.18rem 0.65rem;
        border-radius: 999px; background: #e0e7ff;
        color: #3730a3; font-size: 0.78rem; font-weight: 600;
    }

    /* Sidebar section header */
    .sidebar-header {
        font-size: 0.72rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.07em;
        color: #6b7280; margin: 1rem 0 0.3rem;
    }

    /* Footer */
    .footer { text-align: center; font-size: 0.74rem; color: #9ca3af; margin-top: 2rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state initialisation ──────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history: list[dict] = []

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")

    st.markdown('<p class="sidebar-header">Model</p>', unsafe_allow_html=True)
    model_label = st.selectbox(
        label="model_selector",
        options=list(AVAILABLE_MODELS.keys()),
        index=0,
        label_visibility="collapsed",
    )
    selected_model = AVAILABLE_MODELS[model_label]

    st.markdown('<p class="sidebar-header">Temperature</p>', unsafe_allow_html=True)
    st.caption("Lower = more deterministic · Higher = more creative")
    temperature = st.slider(
        label="temperature_slider",
        min_value=0.0, max_value=1.0, value=0.3, step=0.05,
        label_visibility="collapsed",
    )

    st.markdown('<p class="sidebar-header">Max Tokens</p>', unsafe_allow_html=True)
    max_tokens = st.slider(
        label="max_tokens_slider",
        min_value=100, max_value=800, value=400, step=50,
        label_visibility="collapsed",
    )

    st.divider()

    show_raw_json = st.toggle("🔧 Show raw JSON output", value=False)

    st.divider()

    if st.button("🗑️ Clear History", use_container_width=True):
        st.session_state.history = []
        st.success("History cleared.")

    st.markdown(
        """
        <div style="font-size:0.74rem;color:#9ca3af;margin-top:1rem;">
        Free-tier Groq API<br>
        Model: <code style="font-size:0.7rem;">{}</code>
        </div>
        """.format(selected_model),
        unsafe_allow_html=True,
    )

# ── Main layout ───────────────────────────────────────────────────────────────
col_main, col_history = st.columns([3, 2], gap="large")

with col_main:
    # Hero banner
    st.markdown(
        """
        <div class="hero">
            <h1>🧠 Early Emotional Distress Detection</h1>
            <p>AI-powered emotional analysis using Groq LLM &nbsp;·&nbsp; Academic Prototype v2</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "Enter a paragraph describing how you feel. The AI will analyse it for "
        "emotional distress signals and return a structured assessment."
    )
    st.divider()

    # ── Input section ─────────────────────────────────────────────────────────
    st.subheader("📝 Your Text")
    user_input = st.text_area(
        label="user_text",
        label_visibility="collapsed",
        placeholder=(
            "Example: I have been feeling really overwhelmed lately. "
            "Nothing brings me joy anymore and I struggle to get out of bed most mornings…"
        ),
        height=150,
    )

    _, btn_col = st.columns([4, 1])
    with btn_col:
        analyse_btn = st.button("Analyse ➜", type="primary", use_container_width=True)

    st.divider()

    # ── Analysis logic ────────────────────────────────────────────────────────
    if analyse_btn:

        # Input preprocessing
        cleaned_input, input_error = input_preprocessing(user_input)

        if input_error:
            st.warning(f"⚠️  {input_error}")
            logger.warning("Input rejected: %s", input_error)
            st.stop()

        # Call LLM
        with st.spinner("Analysing with Groq LLM…"):
            try:
                raw_response = get_distress_analysis(
                    cleaned_input,
                    model=selected_model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
            except EnvironmentError as exc:
                logger.error("Configuration error: %s", exc)
                st.error(
                    "🔑 **Configuration Error**\n\n"
                    "Your Groq API key is missing. Add `GROQ_API_KEY` to your `.env` file and restart."
                )
                st.stop()
            except ConnectionError as exc:
                logger.error("Network error: %s", exc)
                st.error(
                    "🌐 **Network Error**\n\n"
                    "Could not reach the Groq API. Please check your internet connection and try again."
                )
                st.stop()
            except ValueError as exc:
                logger.error("API/value error: %s", exc)
                st.error(
                    f"⚠️ **API Error**\n\n{exc}"
                )
                st.stop()

        # Parse JSON
        try:
            result = parse_json_response(raw_response)
        except ValueError as exc:
            logger.error("JSON parse error: %s", exc)
            st.error(
                "❌ **Response Parse Error**\n\n"
                "The model returned a response that could not be read as JSON. "
                "Try again or lower the temperature."
            )
            if show_raw_json:
                st.code(raw_response, language="text")
            st.stop()

        # Validate fields
        errors = validate_response(result)
        if errors:
            st.warning(
                "⚠️  **Partial response** — some fields did not pass validation:\n\n"
                + "\n".join(f"- {e}" for e in errors)
            )
            logger.warning("Validation issues: %s", errors)

        # Extract fields
        emotional_category = result.get("emotional_category", "Unknown")
        distress_level     = result.get("distress_level", "Unknown")
        confidence_score   = result.get("confidence_score", 0)
        explanation        = result.get("explanation", "—")
        supportive         = result.get("supportive_response", "—")

        # ── Results ───────────────────────────────────────────────────────────
        st.subheader("📊 Analysis Results")

        # Emotional category + confidence badge
        st.markdown('<p class="label">Emotional Category</p>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="value-box">🎭 &nbsp;<strong>{emotional_category}</strong>'
            f'&nbsp;&nbsp;<span class="conf-badge">Confidence: {confidence_score}%</span></div>',
            unsafe_allow_html=True,
        )

        # Distress level badge
        st.markdown('<p class="label">Distress Level</p>', unsafe_allow_html=True)
        if distress_level == "Low":
            st.success(f"🟢  **{distress_level}** — Minimal signs of emotional distress detected.")
        elif distress_level == "Moderate":
            st.warning(f"🟡  **{distress_level}** — Notable signs of emotional distress detected.")
        elif distress_level == "High":
            st.error(f"🔴  **{distress_level}** — Significant emotional distress detected.")
        else:
            st.info(f"ℹ️  Distress Level: **{distress_level}**")

        # ── Severity meter ────────────────────────────────────────────────────
        bar_val = severity_bar_value(result)
        st.markdown('<p class="label" style="margin-top:0.8rem;">Severity Meter</p>', unsafe_allow_html=True)

        bar_col1, bar_col2, bar_col3 = st.columns([1, 6, 1])
        with bar_col1:
            st.markdown("<small>Low</small>", unsafe_allow_html=True)
        with bar_col2:
            st.progress(bar_val / 100)
        with bar_col3:
            st.markdown("<small>High</small>", unsafe_allow_html=True)
        st.caption(f"Severity index: **{bar_val}/100** (based on distress level and confidence score)")

        # Explanation
        st.markdown(
            '<p class="label" style="margin-top:0.8rem;">Explanation</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="value-box">📋 &nbsp;{explanation}</div>',
            unsafe_allow_html=True,
        )

        # Supportive response
        st.markdown('<p class="label">Supportive Response</p>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="value-box" style="border-left-color:#66bb6a;">'
            f'💚 &nbsp;<em>{supportive}</em></div>',
            unsafe_allow_html=True,
        )

        # High distress safety banner
        if distress_level == "High":
            st.markdown(
                """
                <div class="safety-banner">
                    🆘 <strong>Please reach out for support.</strong><br>
                    You do not have to face this alone. Talk to a trusted friend, family member,
                    or a professional counsellor. If you are in immediate distress,
                    contact your local helpline or emergency services.
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Raw JSON
        if show_raw_json:
            with st.expander("🔧 Raw JSON response", expanded=False):
                st.json(result)

        # ── Save to history ───────────────────────────────────────────────────
        st.session_state.history.insert(0, {
            "input":       cleaned_input[:120] + ("…" if len(cleaned_input) > 120 else ""),
            "category":    emotional_category,
            "level":       distress_level,
            "confidence":  confidence_score,
            "explanation": explanation,
            "model":       model_label,
        })

# ── History column ────────────────────────────────────────────────────────────
with col_history:
    st.subheader("🕓 Session History")

    if not st.session_state.history:
        st.info("No analyses yet. Enter some text and click **Analyse ➜**")
    else:
        for i, entry in enumerate(st.session_state.history):
            level  = entry["level"]
            emoji  = {"Low": "🟢", "Moderate": "🟡", "High": "🔴"}.get(level, "⚪")

            st.markdown(
                f"""
                <div class="history-card">
                    <h4>{emoji} &nbsp;{entry['category']} — {level}</h4>
                    <p style="font-size:0.85rem;color:#4b5563;margin:0.2rem 0 0.4rem;">
                        <em>"{entry['input']}"</em>
                    </p>
                    <p style="font-size:0.83rem;color:#374151;margin:0;">
                        {entry['explanation']}
                    </p>
                    <p class="history-meta">
                        Confidence {entry['confidence']}% &nbsp;·&nbsp; {entry['model']}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="footer">
        Academic Prototype v2 &nbsp;·&nbsp;
        Early Emotional Distress Detection via AI &nbsp;·&nbsp;
        Powered by <a href="https://groq.com" target="_blank">Groq</a>
    </div>
    """,
    unsafe_allow_html=True,
)
