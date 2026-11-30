
import streamlit as st
import pandas as pd
from transformers import pipeline

# Page settings
st.set_page_config(
    page_title="Customer Feedback Analyzer",
    page_icon="📊",
    layout="centered"
)

# Load AI model
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest"
    )

# Application title
st.title("📊 Customer Feedback Analyzer")
st.write("Analyze customer reviews using AI.")

st.divider()

# Upload CSV
st.subheader("Upload Customer Data")

uploaded_file = st.file_uploader(
    "Choose a CSV file",
    type=["csv"]
)

# Read dataset
if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("customer_feedback.csv")

# Validate dataset
if "feedback" not in df.columns:
    st.error("CSV must contain a feedback column.")
    st.stop()

df = df.dropna(subset=["feedback"]).copy()
df["feedback"] = df["feedback"].astype(str).str.strip()
df = df[df["feedback"] != ""]

if df.empty:
    st.warning("No customer feedback available.")
    st.stop()

# Analyze button
if st.button("Analyze Feedback", type="primary"):

    with st.spinner("AI is analyzing feedback..."):

        model = load_model()

        predictions = model(
            df["feedback"].tolist(),
            batch_size=8,
            truncation=True,
            max_length=256
        )

        df["sentiment"] = [
            p["label"].capitalize() for p in predictions
        ]

        df["confidence"] = [
            round(p["score"] * 100, 2)
            for p in predictions
        ]

        st.session_state["results"] = df

# Display results
if "results" in st.session_state:

    result = st.session_state["results"]

    st.divider()
    st.subheader("Analysis Summary")

    total = len(result)

    positive = (result["sentiment"] == "Positive").sum()
    negative = (result["sentiment"] == "Negative").sum()
    neutral = (result["sentiment"] == "Neutral").sum()

    col1, col2 = st.columns(2)

    col1.metric("Total Reviews", total)
    col2.metric("Positive Reviews", positive)

    col3, col4 = st.columns(2)

    col3.metric("Negative Reviews", negative)
    col4.metric("Neutral Reviews", neutral)

    # Feedback table
    st.divider()
    st.subheader("Customer Feedback Results")

    st.dataframe(
        result,
        use_container_width=True,
        hide_index=True
    )

    # Download report
    csv = result.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Analysis Report",
        data=csv,
        file_name="feedback_analysis.csv",
        mime="text/csv"
    )

else:

    st.info("Upload your CSV or use the sample dataset, then click Analyze Feedback.")
