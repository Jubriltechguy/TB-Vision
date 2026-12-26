
import streamlit as st
from src.ui import apply_global_style, render_sidebar

st.set_page_config(
    page_title="TB-Vision AI",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_global_style()
render_sidebar()

st.markdown(
    '<div class="hero-title">TB-Vision AI</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="hero-subtitle">'
    'Explainable tuberculosis screening from chest X-ray and CT imaging using MobileNetV4.'
    '</div>',
    unsafe_allow_html=True
)

st.info(
    "Academic research prototype — not intended for clinical diagnosis."
)

st.subheader("Choose an imaging workflow")

c1, c2 = st.columns(2, gap="large")

with c1:
    st.markdown("### 🩻 Chest X-ray")
    st.write(
        "Single-image TB classification with validation-derived threshold "
        "and post-hoc explainability."
    )
    st.page_link(
        "pages/1_Xray_Analysis.py",
        label="Open X-ray Analysis →"
    )

with c2:
    st.markdown("### 🧠 Chest CT")
    st.write(
        "Patient-level CT analysis from 64 representative thoracic slices with real model inference."
    )
    st.page_link(
        "pages/2_CT_Analysis.py",
        label="Open CT Analysis →"
    )

st.divider()

m1, m2, m3, m4 = st.columns(4)

m1.metric("X-ray Accuracy", "98.70%")
m2.metric("X-ray Sensitivity", "100.00%")
m3.metric("CT Patient Accuracy", "93.75%")
m4.metric("CT Patient ROC-AUC", "1.0000")

st.caption(
    "X-ray metrics are image-level on 460 test images. "
    "CT metrics are patient-level on 16 independent test patients."
)
