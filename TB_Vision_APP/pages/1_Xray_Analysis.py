
import time
from PIL import Image
import streamlit as st
import torch

from src.ui import apply_global_style, render_sidebar
from src.config import XRAY_MODEL_PATH
from src.xray_inference import (
    load_threshold,
    load_xray_model,
    prepare_image,
    predict_probability,
    classify_xray,
    generate_gradcam_pp,
    generate_binary_scorecam,
)

st.set_page_config(
    page_title="X-ray Analysis | TB-Vision AI",
    page_icon="🩻",
    layout="wide",
)

apply_global_style()
render_sidebar()

st.markdown(
    '<div class="hero-title">🩻 Chest X-ray Analysis</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="hero-subtitle">'
    'Single-image tuberculosis classification with explainable AI.'
    '</div>',
    unsafe_allow_html=True
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

@st.cache_resource(show_spinner=False)
def get_model():
    return load_xray_model(
        DEVICE
    )

if not XRAY_MODEL_PATH.exists():
    st.error(
        "The trained X-ray checkpoint is not in the deployment models folder."
    )
    st.code(
        "models/xray_mobilenetv4_conv_small_best.pt"
    )
    st.stop()

try:
    model, checkpoint = get_model()
    threshold = load_threshold()
except Exception as exc:
    st.error(
        f"Could not load the X-ray model: {exc}"
    )
    st.stop()

with st.expander(
    "Model status",
    expanded=False
):
    st.success(
        "X-ray MobileNetV4 checkpoint loaded."
    )
    st.write(
        f"**Device:** {DEVICE}"
    )
    st.write(
        f"**Decision threshold:** {threshold:.6f}"
    )
    st.write(
        f"**Checkpoint epoch:** {checkpoint.get('epoch', 'N/A')}"
    )

uploaded = st.file_uploader(
    "Upload a chest X-ray",
    type=["png", "jpg", "jpeg"],
    help="Use a frontal chest radiograph in PNG/JPG/JPEG format.",
)

if uploaded is None:
    st.info(
        "Upload a chest X-ray to begin analysis."
    )
    st.stop()

try:
    image = Image.open(
        uploaded
    ).convert(
        "RGB"
    )
except Exception:
    st.error(
        "The uploaded file could not be read as an image."
    )
    st.stop()

preview_col, info_col = st.columns(
    [1.25, 1],
    gap="large"
)

with preview_col:
    st.image(
        image,
        caption="Uploaded chest X-ray",
        use_column_width=True
    )

with info_col:
    st.markdown("### Image check")
    st.write(
        f"**Filename:** {uploaded.name}"
    )
    st.write(
        f"**Original size:** {image.width} × {image.height}"
    )
    st.write(
        "**Deployment input:** 224 × 224 × 3"
    )
    st.write(
        "**Backbone:** MobileNetV4-Conv-Small"
    )

    analyse = st.button(
        "Analyse X-ray",
        type="primary",
        use_container_width=True
    )

if not analyse:
    st.caption(
        "No prediction is generated until Analyse X-ray is clicked."
    )
    st.stop()

status = st.status(
    "Running X-ray analysis...",
    expanded=True
)

try:
    status.write(
        "Validating and preprocessing image..."
    )

    rgb_original, resized, rgb_float, input_tensor = prepare_image(
        image
    )

    status.write(
        "Running MobileNetV4 inference..."
    )

    probability = predict_probability(
        model,
        input_tensor,
        DEVICE
    )

    predicted_label, predicted_class = classify_xray(
        probability,
        threshold
    )

    status.write(
        "Generating Grad-CAM++ explanation..."
    )

    gradcam_map, gradcam_overlay = generate_gradcam_pp(
        model,
        input_tensor,
        rgb_float,
        target_class=predicted_label,
        device=DEVICE
    )

    status.write(
        "Generating Binary Score-CAM explanation..."
    )

    scorecam_map, scorecam_overlay = generate_binary_scorecam(
        model,
        rgb_float,
        target_class=predicted_label,
        device=DEVICE,
        batch_size=32
    )

    status.update(
        label="Analysis completed",
        state="complete",
        expanded=False
    )

except Exception as exc:
    status.update(
        label="Analysis failed",
        state="error",
        expanded=True
    )
    st.exception(
        exc
    )
    st.stop()

st.divider()
st.subheader("AI Assessment")

r1, r2, r3 = st.columns(3)

with r1:
    st.metric(
        "Prediction",
        predicted_class
    )

with r2:
    st.metric(
        "TB Probability",
        f"{probability:.2%}"
    )

with r3:
    st.metric(
        "Decision Threshold",
        f"{threshold:.2%}"
    )

if predicted_label == 1:
    st.error(
        "Model classification: Tuberculosis"
    )
else:
    st.success(
        "Model classification: Normal"
    )

st.caption(
    "The probability is the model's TB score. "
    "The final class is determined using the threshold selected from validation data."
)

st.divider()
st.subheader("Explainability")

x1, x2, x3 = st.columns(3)

with x1:
    st.image(
        resized,
        caption="Model input",
        use_column_width=True
    )

with x2:
    st.image(
        gradcam_overlay,
        caption="Grad-CAM++",
        use_column_width=True
    )

with x3:
    st.image(
        scorecam_overlay,
        caption="Binary Score-CAM",
        use_column_width=True
    )

st.warning(
    "The highlighted regions indicate areas associated with the model output. "
    "They must not be interpreted as confirmed tuberculosis lesion boundaries."
)

with st.expander(
    "Technical details"
):
    st.markdown(
        f"""
        - **Model:** MobileNetV4-Conv-Small
        - **Input:** 224 × 224 × 3
        - **Pretraining:** ImageNet
        - **Decision threshold:** {threshold:.6f}
        - **Inference device:** {DEVICE}
        - **XAI:** Grad-CAM++ + Binary Score-CAM
        - **Final test accuracy:** 98.70%
        - **Final test sensitivity:** 100.00%
        - **Final test specificity:** 98.42%
        - **Final test ROC-AUC:** 99.99%
        """
    )

st.info(
    "Research Use Only: This system is an academic research prototype "
    "and must not replace assessment by a qualified healthcare professional."
)
