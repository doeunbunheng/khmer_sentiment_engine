"""Corrections Dashboard (Admin only) — view human corrections and model accuracy.

Shows:
  1. Stats cards: total corrections, model accuracy, correct/wrong counts
  2. Correction history table with filters
  3. Per-class breakdown (which classes are most often wrong)
"""

import pandas as pd
import streamlit as st

from app.api_client import ApiError
from app.dashboard_utils import current_auth, get_client, handle_api_error

# ---- Page header ----

st.title("📊 Corrections Dashboard")
st.caption(
    "Track how often the model is wrong and what users correct. "
    "This data helps improve the model over time."
)
st.divider()

# ---- Auth check ----

auth = current_auth()
if auth is None:
    st.stop()
if auth["role"] != "Admin":
    st.error("Admin role required to view corrections.", icon=":material/lock:")
    st.stop()

client = get_client(st.session_state.dashboard_base_url)

# ---- Load data ----

stats = None
corrections = []

try:
    stats = client.correction_stats(token=auth["token"])
except ApiError:
    pass

try:
    corrections = client.corrections(limit=500, token=auth["token"])
except ApiError as exc:
    handle_api_error(exc, client, auth)
    st.stop()

# ---- Stats cards ----

st.markdown("#### 📈 Model Accuracy from Corrections")

if stats and stats.get("total_corrections", 0) > 0:
    total = stats["total_corrections"]
    correct = stats["model_was_correct"]
    wrong = stats["model_was_wrong"]
    accuracy = stats["accuracy_pct"]

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="Total Corrections",
            value=total,
            help="How many times users corrected the model",
            border=True,
        )
    with col2:
        st.metric(
            label="Model Was Correct",
            value=correct,
            delta=f"+{accuracy}%",
            help="Predictions that users confirmed as correct",
            border=True,
        )
    with col3:
        st.metric(
            label="Model Was Wrong",
            value=wrong,
            delta=f"-{100 - accuracy:.1f}%",
            delta_color="inverse",
            help="Predictions that users changed",
            border=True,
        )
    with col4:
        st.metric(
            label="Accuracy",
            value=f"{accuracy}%",
            help="Percentage of predictions that were correct",
            border=True,
        )

    # ---- Per-class breakdown ----
    if corrections:
        st.divider()
        st.markdown("#### 📋 Per-Class Breakdown")

        df = pd.DataFrame(corrections)

        # Count how often each original label was corrected
        per_class = df.groupby("original_label").agg(
            total=("id", "count"),
            corrected_to_positive=("corrected_label", lambda x: (x == "positive").sum()),
            corrected_to_negative=("corrected_label", lambda x: (x == "negative").sum()),
            corrected_to_neutral=("corrected_label", lambda x: (x == "neutral").sum()),
        ).reset_index()

        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown("**When model says POSITIVE, users change to:**")
            row = per_class[per_class["original_label"] == "positive"]
            if not row.empty:
                r = row.iloc[0]
                cols = st.columns(3)
                with cols[0]:
                    st.metric("Negative", int(r["corrected_to_negative"]), border=True)
                with cols[1]:
                    st.metric("Neutral", int(r["corrected_to_neutral"]), border=True)
                with cols[2]:
                    st.metric("Stayed Positive", int(r["total"]) - int(r["corrected_to_negative"]) - int(r["corrected_to_neutral"]), border=True)

        with col_b:
            st.markdown("**When model says NEGATIVE, users change to:**")
            row = per_class[per_class["original_label"] == "negative"]
            if not row.empty:
                r = row.iloc[0]
                cols = st.columns(3)
                with cols[0]:
                    st.metric("Positive", int(r["corrected_to_positive"]), border=True)
                with cols[1]:
                    st.metric("Neutral", int(r["corrected_to_neutral"]), border=True)
                with cols[2]:
                    st.metric("Stayed Negative", int(r["total"]) - int(r["corrected_to_positive"]) - int(r["corrected_to_neutral"]), border=True)

else:
    # No corrections yet
    st.info(
        "No corrections recorded yet. Users can correct predictions "
        "on the **Analyze a comment** page by clicking the correction buttons.",
        icon=":material/info:",
    )

# ---- Correction history ----

if corrections:
    st.divider()
    st.markdown("#### 📜 Correction History")

    df = pd.DataFrame(corrections)
    df.columns = ["ID", "Analysis ID", "Original", "Corrected", "Text Preview", "Corrected By", "Date"]

    # Filters
    col_filter1, col_filter2, col_filter3 = st.columns(3)

    with col_filter1:
        filter_original = st.selectbox(
            "Filter by original label",
            options=["All", "positive", "negative", "neutral"],
            key="filter_original",
        )
    with col_filter2:
        filter_corrected = st.selectbox(
            "Filter by corrected label",
            options=["All", "positive", "negative", "neutral"],
            key="filter_corrected",
        )
    with col_filter3:
        filter_user = st.selectbox(
            "Filter by user",
            options=["All"] + sorted(df["Corrected By"].dropna().unique().tolist()),
            key="filter_user",
        )

    # Apply filters
    filtered = df.copy()
    if filter_original != "All":
        filtered = filtered[filtered["Original"] == filter_original]
    if filter_corrected != "All":
        filtered = filtered[filtered["Corrected"] == filter_corrected]
    if filter_user != "All":
        filtered = filtered[filtered["Corrected By"] == filter_user]

    # Show count
    st.caption(f"Showing {len(filtered)} of {len(df)} corrections")

    # Display table
    if not filtered.empty:
        # Highlight wrong predictions in red
        def highlight_wrong(row):
            if row["Original"] != row["Corrected"]:
                return ["background-color: #fee2e2"] * len(row)
            return [""] * len(row)

        styled = filtered.style.apply(highlight_wrong, axis=1)
        st.dataframe(
            styled,
            use_container_width=True,
            height=400,
            column_config={
                "ID": st.column_config.NumberColumn("ID", width="small"),
                "Analysis ID": st.column_config.NumberColumn("Analysis ID", width="small"),
                "Original": st.column_config.TextColumn("Original", width="medium"),
                "Corrected": st.column_config.TextColumn("Corrected", width="medium"),
                "Text Preview": st.column_config.TextColumn("Text Preview", width="large"),
                "Corrected By": st.column_config.TextColumn("By", width="medium"),
                "Date": st.column_config.TextColumn("Date", width="medium"),
            },
        )
    else:
        st.info("No corrections match your filters.")

# ---- Footer ----

st.divider()
st.caption(
    "💡 Corrections are saved when users click the correction buttons on the "
    "Analyze a comment page. This data can be used to retrain and improve the model."
)
