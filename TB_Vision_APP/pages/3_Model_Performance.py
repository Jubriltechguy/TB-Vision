
import streamlit as st
import pandas as pd
from src.ui import apply_global_style, render_sidebar

st.set_page_config(
    page_title="Model Performance | TB-Vision AI",
    page_icon="📊",
    layout="wide"
)

apply_global_style()
render_sidebar()

st.title("📊 Model Performance")
st.caption(
    "Independent test-set results from the completed experimental pipelines."
)

results = pd.DataFrame([
    {
        "Modality": "X-ray",
        "Evaluation unit": "Image",
        "Test units": 460,
        "Accuracy": 0.9870,
        "Precision": 0.9302,
        "Sensitivity": 1.0000,
        "Specificity": 0.9842,
        "F1-score": 0.9639,
        "ROC-AUC": 0.9999,
    },
    {
        "Modality": "CT",
        "Evaluation unit": "Patient",
        "Test units": 16,
        "Accuracy": 0.9375,
        "Precision": 1.0000,
        "Sensitivity": 0.8750,
        "Specificity": 1.0000,
        "F1-score": 0.9333,
        "ROC-AUC": 1.0000,
    },
])

st.dataframe(
    results.style.format({
        "Accuracy": "{:.2%}",
        "Precision": "{:.2%}",
        "Sensitivity": "{:.2%}",
        "Specificity": "{:.2%}",
        "F1-score": "{:.2%}",
        "ROC-AUC": "{:.4f}",
    }),
    use_container_width=True,
    hide_index=True,
)

st.warning(
    "The two modalities were evaluated under different conditions. "
    "These numbers are not a formal proof that one modality is superior."
)
