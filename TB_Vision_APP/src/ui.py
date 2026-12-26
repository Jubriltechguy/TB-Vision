
import streamlit as st

def apply_global_style():
    st.markdown(
        """
        <style>
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        .hero-title {
            font-size: 2.35rem;
            font-weight: 800;
            margin-bottom: .15rem;
            line-height: 1.12;
        }
        .hero-subtitle {
            font-size: 1rem;
            color: #6a6a6a;
            margin-bottom: 1.5rem;
        }
        .result-card {
            border: 1px solid rgba(120,120,120,.22);
            border-radius: 16px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
        }
        .research-note {
            font-size: .9rem;
            color: #6d6d6d;
        }
        div[data-testid="stMetric"] {
            border: 1px solid rgba(120,120,120,.20);
            border-radius: 14px;
            padding: .8rem 1rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

def render_sidebar():
    with st.sidebar:
        st.markdown("## 🫁 TB-Vision AI")
        st.caption("Explainable TB screening research prototype")
        st.divider()

        st.page_link("app.py", label="Home", icon="🏠")
        st.page_link("pages/1_Xray_Analysis.py", label="X-ray Analysis", icon="🩻")
        st.page_link("pages/2_CT_Analysis.py", label="CT Analysis", icon="🧠")
        st.page_link("pages/3_Model_Performance.py", label="Model Performance", icon="📊")
        st.page_link("pages/4_About.py", label="About", icon="ℹ️")

        st.divider()
        st.caption("Research use only")
        st.caption("Not for clinical diagnosis")
