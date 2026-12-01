
import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import json
import re
import os
import plotly.express as px

from tensorflow.keras.preprocessing.text import tokenizer_from_json
from tensorflow.keras.preprocessing.sequence import pad_sequences


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Comment Toxicity Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F5F7FB;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #172554;
}

.subtitle {
    color: #64748B;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
}

div.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #172554;
}

section[data-testid="stSidebar"] * {
    color: white;
}

.result-card {
    background-color: white;
    border-radius: 12px;
    padding: 20px;
    border: 1px solid #E2E8F0;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

ARTIFACT_DIR = "artifacts"

MODEL_PATH = os.path.join(
    ARTIFACT_DIR,
    "bilstm_model.keras"
)

TOKENIZER_PATH = os.path.join(
    ARTIFACT_DIR,
    "tokenizer.json"
)

CONFIG_PATH = os.path.join(
    ARTIFACT_DIR,
    "config.json"
)


LABELS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate"
]


# --------------------------------------------------
# LOAD MODEL AND TOKENIZER
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not os.path.exists(TOKENIZER_PATH):
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    if not os.path.exists(CONFIG_PATH):
        raise FileNotFoundError(
            f"Config not found: {CONFIG_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(TOKENIZER_PATH, "r", encoding="utf-8") as f:
        tokenizer = tokenizer_from_json(f.read())

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    return model, tokenizer, config


try:
    model, tokenizer, config = load_model()

    MAX_LEN = int(config["max_len"])
    MAX_WORDS = int(config["max_words"])
    LABELS = config.get("labels", LABELS)
    DEFAULT_THRESHOLD = float(config.get("threshold", 0.5))

except Exception as e:

    st.error(f"Unable to load model: {e}")
    st.info(
        "Check that your artifacts folder contains "
        "the trained model, tokenizer and config files."
    )
    st.stop()


# --------------------------------------------------
# TEXT PREPROCESSING
# --------------------------------------------------

def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_comments(comments, threshold):

    cleaned_comments = [
        clean_text(comment)
        for comment in comments
    ]

    sequences = tokenizer.texts_to_sequences(
        cleaned_comments
    )

    padded_sequences = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    probabilities = model.predict(
        padded_sequences,
        verbose=0
    )

    if probabilities.ndim == 1:
        probabilities = probabilities.reshape(-1, 1)

    if probabilities.shape[1] != len(LABELS):
        raise ValueError(
            "Model output does not match the number of labels. "
            "Check config.json and model architecture."
        )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    results = pd.DataFrame(
        probabilities * 100,
        columns=LABELS
    )

    results.insert(
        0,
        "comment_text",
        comments
    )

    results.insert(
        1,
        "clean_text",
        cleaned_comments
    )

    results["any_toxicity"] = predictions.any(
        axis=1
    ).astype(int)

    results["predicted_categories"] = [
        ", ".join(
            LABELS[j]
            for j in range(len(LABELS))
            if predictions[i, j] == 1
        ) or "None"
        for i in range(len(predictions))
    ]

    return results, probabilities


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🛡️ AI Comment Toxicity Detector</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Comment Toxicity Detection System'
    '</div>',
    unsafe_allow_html=True
)

st.write("")

st.success(
    "Model successfully loaded. Ready to analyze comments."
)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🛡️AI Comment Toxicity Detector")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Analyze Comment",
        "Batch Analysis",
        "About Project"
    ]
)

st.sidebar.markdown("---")

threshold = st.sidebar.slider(
    "Toxicity Threshold",
    min_value=0.10,
    max_value=0.90,
    value=min(
        max(DEFAULT_THRESHOLD, 0.10),
        0.90
    ),
    step=0.05
)

st.sidebar.caption(
    "Higher threshold means stricter toxicity detection."
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Powered by BiLSTM and NLP"
)


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.subheader("Dashboard Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Model Architecture",
        "BiLSTM"
    )

    col2.metric(
        "Toxicity Categories",
        len(LABELS)
    )

    col3.metric(
        "Detection Threshold",
        f"{threshold:.0%}"
    )

    st.markdown("---")

    st.subheader("Six Toxicity Categories")

    category_names = [
        "Toxic",
        "Severe Toxic",
        "Obscene",
        "Threat",
        "Insult",
        "Identity Hate"
    ]

    cols = st.columns(3)

    for i, category in enumerate(category_names):

        with cols[i % 3]:

            st.markdown(
                f"""
                <div class="result-card">
                    <h4 style="color:#172554;">
                        {category}
                    </h4>
                    <p style="color:#64748B;">
                        Detect and classify {category.lower()}
                        comments.
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    st.subheader("System Information")

    st.write(
        "The application uses a trained Bidirectional "
        "Long Short-Term Memory (BiLSTM) neural network "
        "to classify comments into six toxicity categories."
    )


# --------------------------------------------------
# SINGLE COMMENT ANALYSIS
# --------------------------------------------------

elif page == "Analyze Comment":

    st.subheader("Analyze Individual Comment")

    st.write(
        "Enter a comment below to check whether it contains toxic content."
    )

    comment = st.text_area(
        "Enter your comment",
        placeholder="Type your comment here...",
        height=150
    )

    if st.button(
        "🔍 Analyze Comment",
        use_container_width=True
    ):

        if not comment.strip():

            st.warning(
                "Please enter a comment before analyzing."
            )

        else:

            with st.spinner("Analyzing comment..."):

                try:

                    result, probabilities = predict_comments(
                        [comment],
                        threshold
                    )

                    row = probabilities[0]

                    predicted = (
                        row >= threshold
                    )

                    toxic_count = int(predicted.sum())

                    if toxic_count > 0:

                        st.warning(
                            "⚠️ One or more toxicity categories "
                            "crossed the selected threshold."
                        )

                    else:

                        st.success(
                            "✅ No toxicity category crossed "
                            "the selected threshold."
                        )

                    # SUMMARY METRICS

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Highest Toxicity Score",
                        f"{row.max() * 100:.2f}%"
                    )

                    c2.metric(
                        "Categories Detected",
                        f"{toxic_count}/6"
                    )

                    c3.metric(
                        "Overall Status",
                        "Flagged" if toxic_count else "Clean"
                    )

                    st.markdown("---")

                    # CATEGORY RESULTS

                    st.subheader(
                        "Toxicity Category Probabilities"
                    )

                    display_names = [
                        name.replace("_", " ").title()
                        for name in LABELS
                    ]

                    chart_df = pd.DataFrame({
                        "Category": display_names,
                        "Probability (%)": row * 100,
                        "Predicted": [
                            "Yes" if x else "No"
                            for x in predicted
                        ]
                    })

                    fig = px.bar(
                        chart_df,
                        x="Category",
                        y="Probability (%)",
                        color="Predicted",
                        color_discrete_map={
                            "Yes": "#EF4444",
                            "No": "#2563EB"
                        },
                        text_auto=".2f",
                        title="Toxicity Probability by Category"
                    )

                    fig.update_layout(
                        plot_bgcolor="white",
                        paper_bgcolor="white",
                        yaxis_range=[0, 100],
                        showlegend=True
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    st.dataframe(
                        chart_df,
                        use_container_width=True,
                        hide_index=True
                    )
                    # DOWNLOAD INDIVIDUAL PREDICTION

                    csv_data = chart_df.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        label="⬇️ Download Analysis Report",
                        data=csv_data,
                        file_name="individual_toxicity_report.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                except Exception as e:

                    st.error(
                        f"Prediction failed: {e}"
                    )


# --------------------------------------------------
# BATCH CSV ANALYSIS
# --------------------------------------------------

elif page == "Batch Analysis":

    st.subheader("Batch Comment Analysis")

    st.write(
        "Upload a CSV file containing comments "
        "to analyze multiple comments simultaneously."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            input_df = pd.read_csv(uploaded_file)

            st.write("Uploaded Dataset")

            st.dataframe(
                input_df.head(10),
                use_container_width=True
            )

            if "comment_text" in input_df.columns:

                selected_column = "comment_text"

            elif "clean_text" in input_df.columns:

                selected_column = "clean_text"

            else:

                selected_column = st.selectbox(
                    "Select comment column",
                    input_df.columns
                )

            st.info(
                f"Selected column: {selected_column}"
            )

            if st.button(
                "🚀 Start Batch Prediction",
                use_container_width=True
            ):

                comments = (
                    input_df[selected_column]
                    .fillna("")
                    .astype(str)
                    .tolist()
                )

                with st.spinner(
                    "Processing comments..."
                ):

                    output_df, probabilities = predict_comments(
                        comments,
                        threshold
                    )

                # SUMMARY

                total_comments = len(output_df)

                flagged_comments = int(
                    output_df["any_toxicity"].sum()
                )

                clean_comments = (
                    total_comments - flagged_comments
                )

                st.success(
                    "Batch prediction completed successfully!"
                )

                m1, m2, m3 = st.columns(3)

                m1.metric(
                    "Total Comments",
                    total_comments
                )

                m2.metric(
                    "Comments Flagged",
                    flagged_comments
                )

                m3.metric(
                    "Clean Comments",
                    clean_comments
                )

                st.markdown("---")

                # SUMMARY CHART

                summary_df = pd.DataFrame({
                    "Status": ["Toxic", "Clean"],
                    "Count": [
                        flagged_comments,
                        clean_comments
                    ]
                })

                fig = px.pie(
                    summary_df,
                    names="Status",
                    values="Count",
                    hole=0.5,
                    color="Status",
                    color_discrete_map={
                        "Toxic": "#EF4444",
                        "Clean": "#22C55E"
                    },
                    title="Comment Classification Summary"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                # CATEGORY COUNTS

                st.subheader(
                    "Category-wise Toxicity Analysis"
                )

                category_counts = {
                    label.replace("_", " ").title():
                    int(
                        (
                            probabilities[:, i]
                            >= threshold
                        ).sum()
                    )
                    for i, label in enumerate(LABELS)
                }

                category_df = pd.DataFrame({
                    "Category": list(category_counts.keys()),
                    "Flagged Comments": list(category_counts.values())
                })

                st.bar_chart(
                    category_df.set_index("Category")
                )

                # RESULTS TABLE

                st.subheader("Prediction Results")

                st.dataframe(
                    output_df,
                    use_container_width=True,
                    hide_index=True
                )

                # DOWNLOAD

                csv_data = output_df.to_csv(
                    index=False
                ).encode("utf-8-sig")

                st.download_button(
                    label="⬇️ Download Prediction Results CSV",
                    data=csv_data,
                    file_name="toxicity_prediction_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as e:

            st.error(
                f"Unable to process CSV file: {e}"
            )


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

elif page == "About Project":

    st.subheader("About the Project")

    st.markdown("""
    ### AI-Based Comment Toxicity Detection

    This project uses Natural Language Processing (NLP)
    and Deep Learning to identify toxic comments.

    **Technology Stack**

    - Python
    - Streamlit
    - TensorFlow / Keras
    - BiLSTM Neural Network
    - Pandas
    - NumPy
    - Plotly

    **Toxicity Categories**

    1. Toxic
    2. Severe Toxic
    3. Obscene
    4. Threat
    5. Insult
    6. Identity Hate

    **Project Objective**

    To identify harmful and abusive online comments
    and support automated content moderation.
    """)

    st.markdown("---")

    st.caption(
        "AI Comment Guard | Deep Learning Project"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown(
    """
    <center>
        <p style="color:#64748B;">
            AI Comment Guard | Powered by BiLSTM and NLP
        </p>
    </center>
    """,
    unsafe_allow_html=True
)
