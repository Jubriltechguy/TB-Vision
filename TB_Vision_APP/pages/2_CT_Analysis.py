
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import streamlit as st
import torch

from src.ui import apply_global_style, render_sidebar
from src.config import CT_MODEL_PATH
from src.ct_inference import (
    load_ct_model,
    load_ct_threshold,
    read_ct_from_uploaded_file,
    harmonise_uploaded_ct,
    select_thoracic_indices,
    prepare_ct_slices,
    predict_ct_slices,
    classify_ct_patient,
    probability_profile_dataframe,
    generate_ct_gradcam_pp,
    generate_ct_binary_scorecam,
    prepare_uploaded_ct_image_set,
    predict_single_ct_image,
)

st.set_page_config(
    page_title="CT Analysis | TB-Vision AI",
    page_icon="🧠",
    layout="wide",
)

apply_global_style()
render_sidebar()

st.markdown(
    '<div class="hero-title">🧠 Chest CT Analysis</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="hero-subtitle">'
    'Patient-level tuberculosis classification from CT slice images or a complete CT study.'
    '</div>',
    unsafe_allow_html=True
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

@st.cache_resource(show_spinner=False)
def get_ct_model():
    return load_ct_model(
        DEVICE
    )

if not CT_MODEL_PATH.exists():
    st.error(
        "The trained CT checkpoint is not in the deployment models folder."
    )
    st.code(
        "models/ct_mobilenetv4_conv_small_best_finetuned.pt"
    )
    st.stop()

try:
    model, checkpoint = get_ct_model()
    threshold = load_ct_threshold()
except Exception as exc:
    st.error(
        f"Could not load the CT model: {exc}"
    )
    st.stop()

with st.expander(
    "Model status",
    expanded=False
):
    st.success(
        "Fine-tuned CT MobileNetV4 checkpoint loaded."
    )
    st.write(
        f"**Device:** {DEVICE}"
    )
    st.write(
        f"**Patient decision threshold:** {threshold:.6f}"
    )
    st.write(
        "**Patient aggregation:** mean of 64 slice probabilities"
    )
    st.write(
        f"**Checkpoint epoch:** {checkpoint.get('epoch', 'N/A')}"
    )

st.markdown("### Choose CT input")

input_mode = st.radio(
    "Input format",
    [
        "CT slice images (PNG/JPG) — easiest",
        "NIfTI volume (.nii / .nii.gz)",
        "DICOM study (.zip)",
    ],
    horizontal=False,
)

# =====================================================================
# MODE A — DIRECT CT IMAGES
# =====================================================================
if input_mode.startswith(
    "CT slice images"
):
    st.info(
        "This is the easiest option. For the official patient-level result, "
        "upload exactly 64 CT slice images belonging to the same patient. "
        "The images should already be windowed/preprocessed similarly to the "
        "CT slices used during model training."
    )

    uploaded_images = st.file_uploader(
        "Upload CT slice images",
        type=[
            "png",
            "jpg",
            "jpeg"
        ],
        accept_multiple_files=True,
        help=(
            "Upload exactly 64 processed CT slices for one patient. "
            "A single image can also be used for a slice-level demo."
        )
    )

    if not uploaded_images:
        st.info(
            "Upload CT images to begin analysis."
        )
        st.stop()

    image_count = len(
        uploaded_images
    )

    st.write(
        f"**Images selected:** {image_count}"
    )

    # Preview first few uploaded images.
    preview_files = uploaded_images[
        :min(
            4,
            image_count
        )
    ]

    preview_cols = st.columns(
        len(
            preview_files
        )
    )

    for col, uploaded in zip(
        preview_cols,
        preview_files
    ):
        with col:
            try:
                preview_image = Image.open(
                    uploaded
                ).convert(
                    "L"
                )

                st.image(
                    preview_image,
                    caption=uploaded.name,
                    use_column_width=True
                )
            except Exception:
                st.warning(
                    f"Could not preview {uploaded.name}"
                )

    # -------------------------------------------------------------
    # SINGLE IMAGE — SLICE DEMO
    # -------------------------------------------------------------
    if image_count == 1:
        st.warning(
            "One image gives only a slice-level demo prediction. "
            "It is NOT the validated patient-level CT assessment."
        )

        if st.button(
            "Analyse Single CT Slice",
            type="primary",
            use_container_width=True
        ):
            try:
                uploaded = uploaded_images[
                    0
                ]

                prepared = prepare_uploaded_ct_image_set([
                    (
                        uploaded.name,
                        uploaded.getvalue()
                    )
                ])

                item = prepared[
                    0
                ]

                probability = predict_single_ct_image(
                    model,
                    item[
                        "pil_image"
                    ],
                    DEVICE
                )

                slice_label = int(
                    probability >=
                    0.5
                )

                slice_class = (
                    "Tuberculosis"
                    if slice_label == 1
                    else "Normal"
                )

                st.divider()
                st.subheader(
                    "Slice-Level Demo Result"
                )

                s1, s2 = st.columns(
                    2
                )

                s1.metric(
                    "Slice Prediction",
                    slice_class
                )

                s2.metric(
                    "Slice TB Probability",
                    f"{probability:.2%}"
                )

                (
                    _,
                    gradcam_overlay
                ) = generate_ct_gradcam_pp(
                    model,
                    item[
                        "array"
                    ],
                    target_class=slice_label,
                    device=DEVICE
                )

                x1, x2 = st.columns(
                    2
                )

                with x1:
                    st.image(
                        item[
                            "array"
                        ],
                        caption="Uploaded CT slice",
                        use_column_width=True,
                        clamp=True
                    )

                with x2:
                    st.image(
                        gradcam_overlay,
                        caption="Grad-CAM++",
                        use_column_width=True
                    )

                st.warning(
                    "This result applies only to this single image. "
                    "Do not compare it directly with the reported 93.75% "
                    "patient-level CT accuracy."
                )

            except Exception as exc:
                st.exception(
                    exc
                )

        st.stop()

    # -------------------------------------------------------------
    # PATIENT-LEVEL IMAGE SET
    # -------------------------------------------------------------
    if image_count != 64:
        st.error(
            f"For the validated patient-level workflow, exactly 64 images "
            f"are required. You currently selected {image_count}."
        )
        st.caption(
            "If you have the full original CT volume instead, use the NIfTI "
            "or DICOM option and the app will automatically generate the 64 slices."
        )
        st.stop()

    analyse_images = st.button(
        "Analyse 64 CT Images",
        type="primary",
        use_container_width=True
    )

    if not analyse_images:
        st.caption(
            "No patient prediction is generated until Analyse 64 CT Images is clicked."
        )
        st.stop()

    status = st.status(
        "Analysing 64 CT images...",
        expanded=True
    )

    try:
        status.write(
            "Reading and ordering uploaded CT images..."
        )

        prepared = prepare_uploaded_ct_image_set([
            (
                uploaded.name,
                uploaded.getvalue()
            )
            for uploaded in uploaded_images
        ])

        processed_arrays = [
            item[
                "array"
            ]
            for item in prepared
        ]

        processed_pil = [
            item[
                "pil_image"
            ]
            for item in prepared
        ]

        filenames = [
            item[
                "filename"
            ]
            for item in prepared
        ]

        status.write(
            "Running MobileNetV4 on 64 slices..."
        )

        slice_probabilities = predict_ct_slices(
            model,
            processed_pil,
            DEVICE,
            batch_size=16
        )

        (
            patient_probability,
            predicted_label,
            predicted_class
        ) = classify_ct_patient(
            slice_probabilities,
            threshold
        )

        selected_indices = np.arange(
            64
        )

        probability_df = probability_profile_dataframe(
            selected_indices,
            slice_probabilities
        )

        highest_pos = int(
            np.argmax(
                slice_probabilities
            )
        )

        lowest_pos = int(
            np.argmin(
                slice_probabilities
            )
        )

        median_value = float(
            np.median(
                slice_probabilities
            )
        )

        median_pos = int(
            np.argmin(
                np.abs(
                    slice_probabilities -
                    median_value
                )
            )
        )

        status.write(
            "Generating Grad-CAM++ for the highest-TB-probability slice..."
        )

        (
            _,
            gradcam_overlay
        ) = generate_ct_gradcam_pp(
            model,
            processed_arrays[
                highest_pos
            ],
            target_class=predicted_label,
            device=DEVICE
        )

        result = {
            "patient_probability": patient_probability,
            "predicted_label": predicted_label,
            "predicted_class": predicted_class,
            "threshold": threshold,
            "slice_probabilities": slice_probabilities,
            "processed_arrays": processed_arrays,
            "filenames": filenames,
            "highest_pos": highest_pos,
            "median_pos": median_pos,
            "lowest_pos": lowest_pos,
            "gradcam_overlay": gradcam_overlay,
            "probability_df": probability_df,
            "input_description": "64 uploaded CT slice images"
        }

        st.session_state[
            "ct_analysis_result"
        ] = result

        status.update(
            label="CT image-set analysis completed",
            state="complete",
            expanded=False
        )

    except Exception as exc:
        status.update(
            label="CT image-set analysis failed",
            state="error",
            expanded=True
        )
        st.exception(
            exc
        )
        st.stop()

# =====================================================================
# MODE B / C — NIFTI OR DICOM
# =====================================================================
else:
    if input_mode.startswith(
        "NIfTI"
    ):
        uploaded = st.file_uploader(
            "Upload a chest CT volume",
            type=[
                "nii",
                "gz"
            ],
            help=(
                "Upload one patient CT as .nii or .nii.gz."
            )
        )
    else:
        uploaded = st.file_uploader(
            "Upload a zipped DICOM study",
            type=[
                "zip"
            ],
            help=(
                "Place one patient's DICOM study in a ZIP file."
            )
        )

    if uploaded is None:
        st.info(
            "Upload one patient CT study to begin analysis."
        )
        st.stop()

    file_size_mb = (
        uploaded.size /
        (
            1024 *
            1024
        )
    )

    f1, f2 = st.columns(
        2
    )

    with f1:
        st.write(
            f"**Filename:** {uploaded.name}"
        )

    with f2:
        st.write(
            f"**Upload size:** {file_size_mb:.1f} MB"
        )

    analyse = st.button(
        "Analyse CT",
        type="primary",
        use_container_width=True
    )

    if not analyse:
        st.caption(
            "No patient prediction is generated until Analyse CT is clicked."
        )
        st.stop()

    status = st.status(
        "Processing CT study...",
        expanded=True
    )

    try:
        uploaded_bytes = uploaded.getvalue()

        status.write(
            "Reading CT study..."
        )

        image, source_metadata = read_ct_from_uploaded_file(
            uploaded_bytes,
            uploaded.name
        )

        status.write(
            "Harmonising orientation, spacing and intensity representation..."
        )

        volume, process_metadata = harmonise_uploaded_ct(
            image
        )

        status.write(
            "Identifying thoracic region..."
        )

        (
            selected_indices,
            raw_lung_scores,
            smoothed_lung_scores
        ) = select_thoracic_indices(
            volume
        )

        status.write(
            "Preparing 64 representative axial slices..."
        )

        (
            processed_arrays,
            processed_pil
        ) = prepare_ct_slices(
            volume,
            selected_indices
        )

        status.write(
            "Running MobileNetV4 on 64 slices..."
        )

        slice_probabilities = predict_ct_slices(
            model,
            processed_pil,
            DEVICE,
            batch_size=16
        )

        (
            patient_probability,
            predicted_label,
            predicted_class
        ) = classify_ct_patient(
            slice_probabilities,
            threshold
        )

        probability_df = probability_profile_dataframe(
            selected_indices,
            slice_probabilities
        )

        highest_pos = int(
            np.argmax(
                slice_probabilities
            )
        )
        lowest_pos = int(
            np.argmin(
                slice_probabilities
            )
        )
        median_value = float(
            np.median(
                slice_probabilities
            )
        )
        median_pos = int(
            np.argmin(
                np.abs(
                    slice_probabilities -
                    median_value
                )
            )
        )

        status.write(
            "Generating Grad-CAM++ for the highest-TB-probability slice..."
        )

        (
            _,
            gradcam_overlay
        ) = generate_ct_gradcam_pp(
            model,
            processed_arrays[
                highest_pos
            ],
            target_class=predicted_label,
            device=DEVICE
        )

        result = {
            "patient_probability": patient_probability,
            "predicted_label": predicted_label,
            "predicted_class": predicted_class,
            "threshold": threshold,
            "source_metadata": source_metadata,
            "process_metadata": process_metadata,
            "selected_indices": selected_indices,
            "slice_probabilities": slice_probabilities,
            "processed_arrays": processed_arrays,
            "highest_pos": highest_pos,
            "median_pos": median_pos,
            "lowest_pos": lowest_pos,
            "gradcam_overlay": gradcam_overlay,
            "probability_df": probability_df,
            "input_description": source_metadata[
                "source_type"
            ]
        }

        st.session_state[
            "ct_analysis_result"
        ] = result

        status.update(
            label="CT analysis completed",
            state="complete",
            expanded=False
        )

    except Exception as exc:
        status.update(
            label="CT analysis failed",
            state="error",
            expanded=True
        )
        st.exception(
            exc
        )
        st.stop()

# =====================================================================
# SHARED PATIENT-LEVEL RESULT UI
# =====================================================================
result = st.session_state[
    "ct_analysis_result"
]

st.divider()
st.subheader(
    "Patient-Level Assessment"
)

m1, m2, m3 = st.columns(
    3
)

with m1:
    st.metric(
        "Prediction",
        result[
            "predicted_class"
        ]
    )

with m2:
    st.metric(
        "Mean TB Probability",
        f"{result['patient_probability']:.2%}"
    )

with m3:
    st.metric(
        "Decision Threshold",
        f"{result['threshold']:.2%}"
    )

if result[
    "predicted_label"
] == 1:
    st.error(
        "Model classification: Tuberculosis"
    )
else:
    st.success(
        "Model classification: Normal"
    )

st.caption(
    "The patient probability is the mean of the 64 slice probabilities. "
    "The final class uses the threshold selected from validation patients."
)

st.divider()
st.subheader(
    "Slice Probability Profile"
)

fig, ax = plt.subplots(
    figsize=(
        10,
        4.2
    )
)

profile = result[
    "probability_df"
]

ax.plot(
    profile[
        "slice_order"
    ],
    profile[
        "tb_probability"
    ],
    marker="o",
    markersize=3,
    linewidth=1.5
)

ax.axhline(
    result[
        "patient_probability"
    ],
    linestyle="--",
    label=(
        f"Patient mean = "
        f"{result['patient_probability']:.3f}"
    )
)

ax.axhline(
    result[
        "threshold"
    ],
    linestyle=":",
    label=(
        f"Patient threshold = "
        f"{result['threshold']:.3f}"
    )
)

ax.set_xlabel(
    "Slice Order"
)
ax.set_ylabel(
    "TB Probability"
)
ax.set_ylim(
    -0.03,
    1.03
)
ax.legend()
ax.set_title(
    "TB Probability Across 64 CT Slices"
)

st.pyplot(
    fig
)

st.divider()
st.subheader(
    "Representative CT Slices"
)

positions = [
    (
        "Lowest probability",
        result[
            "lowest_pos"
        ]
    ),
    (
        "Median-like probability",
        result[
            "median_pos"
        ]
    ),
    (
        "Highest probability",
        result[
            "highest_pos"
        ]
    ),
]

cols = st.columns(
    3
)

for col, (
    title,
    pos
) in zip(
    cols,
    positions
):
    with col:
        st.image(
            result[
                "processed_arrays"
            ][
                pos
            ],
            caption=(
                f"{title}\n"
                f"P(TB)={result['slice_probabilities'][pos]:.3f}"
            ),
            use_column_width=True,
            clamp=True
        )

st.divider()
st.subheader(
    "Explainability"
)

e1, e2 = st.columns(
    2
)

with e1:
    st.image(
        result[
            "processed_arrays"
        ][
            result[
                "highest_pos"
            ]
        ],
        caption=(
            "Highest-TB-probability representative slice"
        ),
        use_column_width=True,
        clamp=True
    )

with e2:
    st.image(
        result[
            "gradcam_overlay"
        ],
        caption="Grad-CAM++",
        use_column_width=True
    )

st.caption(
    "The heatmap is generated for one representative slice and does not "
    "constitute lesion segmentation or clinical localization."
)

scorecam_clicked = st.button(
    "Generate Binary Score-CAM for this slice",
    help=(
        "Score-CAM can be slow on CPU because it requires many model forward passes."
    )
)

if scorecam_clicked:
    with st.spinner(
        "Generating Binary Score-CAM... this can take a while on CPU."
    ):
        try:
            (
                _,
                scorecam_overlay
            ) = generate_ct_binary_scorecam(
                model,
                result[
                    "processed_arrays"
                ][
                    result[
                        "highest_pos"
                    ]
                ],
                target_class=result[
                    "predicted_label"
                ],
                device=DEVICE,
                batch_size=32
            )

            st.image(
                scorecam_overlay,
                caption="Binary Score-CAM",
                use_column_width=True
            )

        except Exception as exc:
            st.error(
                f"Score-CAM could not be generated: {exc}"
            )

with st.expander(
    "Technical details"
):
    st.write(
        f"**Input pathway:** {result.get('input_description', 'CT')}"
    )
    st.write(
        "**Model:** MobileNetV4-Conv-Small"
    )
    st.write(
        "**Patient aggregation:** mean of 64 slice probabilities"
    )
    st.write(
        f"**Patient decision threshold:** {result['threshold']:.6f}"
    )
    st.write(
        f"**Inference device:** {DEVICE}"
    )

    if "source_metadata" in result:
        st.write(
            f"**Original CT size:** {result['source_metadata']['original_size']}"
        )
        st.write(
            f"**Original spacing:** {result['source_metadata']['original_spacing']}"
        )
        st.write(
            f"**Detected intensity mode:** {result['process_metadata']['intensity_mode']}"
        )
        st.write(
            f"**Resampled to 1 mm:** {result['process_metadata']['resampled_to_1mm']}"
        )

st.warning(
    "Research Use Only: the CT model was evaluated on a small cross-dataset cohort. "
    "Direct PNG/JPG image mode assumes that the uploaded slices have already been "
    "prepared similarly to the training images. This tool must not replace clinical "
    "interpretation by a qualified healthcare professional."
)
