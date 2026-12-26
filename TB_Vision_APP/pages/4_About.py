
import streamlit as st
from src.ui import apply_global_style, render_sidebar

st.set_page_config(
    page_title="About | TB-Vision AI",
    page_icon="ℹ️",
    layout="wide"
)

apply_global_style()
render_sidebar()

st.title("ℹ️ About TB-Vision AI")

st.markdown("""
TB-Vision AI is an academic research prototype for tuberculosis classification
from **chest X-ray** and **chest CT** imaging.

### Core model
Both modalities use **MobileNetV4-Conv-Small** with ImageNet transfer learning.

### Explainability
- Grad-CAM++
- Binary Score-CAM

### CT limitation
The Normal and TB CT cohorts originated from different public datasets.
Preprocessing reduced obvious source differences, but residual domain confounding
cannot be completely excluded.

### Disclaimer
This software is **not a medical device** and is **not intended for clinical diagnosis**.
""")


st.markdown("""
### Deployment inputs
- **X-ray:** PNG / JPG / JPEG
- **CT:** NIfTI (`.nii`, `.nii.gz`) or a zipped DICOM study

For CT, the deployment automatically detects whether the uploaded intensities appear
HU-like or already pre-standardized to `[0,1]`, then applies the corresponding
harmonisation path before the 64-slice patient-level analysis.
""")


st.markdown("""
### CT image input
The CT page now accepts **64 PNG/JPG slice images directly**. This is the simplest
deployment pathway when processed CT slices are already available.

A single CT image can also be analysed as a **slice-level demonstration**, but that
result is not equivalent to the validated patient-level CT endpoint.

For a patient-level result from direct images, upload exactly 64 slices belonging
to the same patient.
""")
