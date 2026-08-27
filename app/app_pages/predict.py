"""Analyze a comment — the main prediction screen.

Sends text to POST /predict and renders the full result: sentiment badge,
confidence, the OOD `uncertain` state (amber panel instead of a guess),
language, business aspect hits + matched keywords, and active emotions.
"""

import streamlit as st

from app.api_client import ApiError
from app.dashboard_utils import current_auth, get_client, handle_api_error

EXAMPLES = {
    "": "",
    "Khmer — positive (product)": (
        "ផលិតផលល្អណាស់ គុណភាពល្អ តម្លៃថោកសមរម្យ"
    ),
    "English — negative (delivery)": (
        "The delivery was late and the price was too high"
    ),
    "Mixed — slow service": (
        "សេវាកម្មនៅទីនេះ slow ខ្លាំងណាស់ មិនចូលចិត្តទាល់តែសោះ"
    ),
    "Neutral — factual question": (
        "តើហាងនេះបើកម៉ោងប៉ុន្មាន?"
    ),
}

SENTIMENT_COLORS = {
    "positive": "green",
    "negative": "red",
    "neutral": "gray",
}
SENTIMENT_KHMER = {
    "positive": "វិជ្ជមាន",
    "negative": "អវិជ្ជមាន",
    "neutral": "អព្យាក្រឹត",
}
SENTIMENT_ICONS = {
    "positive": "👍",
    "negative": "👎",
    "neutral": "😐",
}


def render_result(res, auth, client):
    sentiment = res["sentiment"]
    confidence = res["confidence"]

    # ---- Main metrics row ----
    with st.container(horizontal=True):
        st.metric(
            "Sentiment",
            f"{SENTIMENT_ICONS.get(sentiment, '')} {sentiment.title()} · {SENTIMENT_KHMER.get(sentiment, '')}",
            border=True,
        )
        st.metric(
            "Confidence",
            f"{confidence:.1%}",
            delta=None,
            border=True,
        )
        st.metric("Language", res["language"].title(), border=True)

    # ---- Confidence status ----
    if res.get("uncertain"):
        st.warning(
            f"The model is **not sure** about this comment "
            f"(confidence {confidence:.0%} < 90%). "
            "This may need a human review — please verify the prediction below.",
            icon=":material/warning:",
        )
    else:
        st.success(
            f"Confident prediction ({confidence:.0%} ≥ 90%).",
            icon=":material/verified:",
        )

    # ---- Aspects and Emotions side by side ----
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.markdown("**📦 Business aspects**")
            aspects = res.get("aspects", {}).get("business_aspects", {})
            hits = {name: a for name, a in aspects.items() if a.get("hit")}
            if not hits:
                st.caption("No business aspect detected.")
            else:
                for name, a in hits.items():
                    st.badge(name, icon=":material/check_circle:", color="blue")
                    keywords = a.get("keywords", [])
                    if keywords:
                        st.caption(f"Keywords: {', '.join(keywords)}")
    with col2:
        with st.container(border=True):
            st.markdown("**💭 Emotions**")
            emotions = res.get("aspects", {}).get("emotions", {})
            active = emotions.get("active", [])
            scores = emotions.get("scores", {})
            if not active:
                st.caption("No strong emotions detected.")
            else:
                for e in active:
                    score = scores.get(e, 0.0)
                    st.badge(
                        f"{e} {score:.0%}",
                        icon=":material/sentiment_satisfied:",
                    )

    # ---- Save status ----
    if res.get("saved_id"):
        st.toast(f"Feedback saved to database (id: {res['saved_id']})", icon=":material/save:")
    elif res.get("saved_error"):
        st.caption("Could not save this feedback (consent or storage issue).")

    # ---- Correction buttons ----
    analysis_id = res.get("analysis_id")
    if analysis_id:
        st.divider()
        st.markdown("##### 📝 Was this prediction correct?")

        cols = st.columns(4)
        with cols[0]:
            if st.button(
                "👍 Positive",
                key="corr_pos",
                use_container_width=True,
                type="secondary",
            ):
                _submit_correction(
                    client, auth, analysis_id, sentiment, "positive", res.get("text", "")
                )
        with cols[1]:
            if st.button(
                "👎 Negative",
                key="corr_neg",
                use_container_width=True,
                type="secondary",
            ):
                _submit_correction(
                    client, auth, analysis_id, sentiment, "negative", res.get("text", "")
                )
        with cols[2]:
            if st.button(
                "😐 Neutral",
                key="corr_neu",
                use_container_width=True,
                type="secondary",
            ):
                _submit_correction(
                    client, auth, analysis_id, sentiment, "neutral", res.get("text", "")
                )
        with cols[3]:
            if st.button(
                "⏭️ Skip",
                key="corr_skip",
                use_container_width=True,
                type="secondary",
            ):
                st.toast("Skipped — no correction submitted", icon=":material/more_horiz:")


def _submit_correction(client, auth, analysis_id, original_label, corrected_label, text_preview):
    """Send correction to the API and show confirmation."""
    try:
        client.correct_prediction(
            analysis_id=analysis_id,
            original_label=original_label,
            corrected_label=corrected_label,
            text_preview=text_preview,
            token=auth["token"],
        )
        st.success(
            f"✅ Thank you! Changed from '{original_label}' to '{corrected_label}'",
        )
    except ApiError as exc:
        st.error(f"❌ Could not save correction: {exc}")
    except Exception as exc:
        st.error(f"❌ Unexpected error: {exc}")


# ---- Page layout ----

st.title("💬 Analyze a comment")
st.caption(
    "Paste any comment in Khmer, English, or mixed — the model will tell you "
    "what customers feel and why."
)
st.divider()

auth = current_auth()
client = get_client(st.session_state.dashboard_base_url)

# ---- Example selector ----
col_example, col_btn = st.columns([3, 1])
with col_example:
    example = st.selectbox(
        "Try an example",
        options=list(EXAMPLES),
        key="example_option",
        help="Load a sample comment to see how the analysis works.",
    )
with col_btn:
    if EXAMPLES[example]:
        if st.button(
            "Load example",
            key="load_example_btn",
            icon=":material/play_arrow:",
            use_container_width=True,
        ):
            st.session_state["comment_text"] = EXAMPLES[example]
            st.rerun()

# ---- Comment input form ----
with st.form("predict_form"):
    text = st.text_area(
        "Comment",
        height=140,
        max_chars=4000,
        key="comment_text",
        placeholder=(
            "Type or paste a comment here — Khmer, English, or mixed — "
            "up to 4000 characters..."
        ),
    )
    col_consent, col_submit = st.columns([3, 1])
    with col_consent:
        consent = st.checkbox(
            "Save this feedback to the database (anonymized)",
            value=True,
        )
    with col_submit:
        submitted = st.form_submit_button(
            "Analyze",
            type="primary",
            icon=":material/analytics:",
            use_container_width=True,
        )

# ---- Run prediction ----
if submitted:
    if not text.strip():
        st.error("Please enter a comment first.")
    else:
        with st.spinner("🔍 Analyzing sentiment..."):
            try:
                res = client.predict(text, consent=consent, token=auth["token"])
            except ApiError as exc:
                handle_api_error(exc, client, auth)
            else:
                st.session_state["last_prediction"] = res
                st.space("small")
                render_result(res, auth, client)

# ---- Re-render result if exists (needed for correction button callbacks) ----
elif "last_prediction" in st.session_state:
    st.space("small")
    render_result(st.session_state["last_prediction"], auth, client)
