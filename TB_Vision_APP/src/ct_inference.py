
from __future__ import annotations

from pathlib import Path
import json
import tempfile
import zipfile

import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import timm
import SimpleITK as sitk
from scipy import ndimage

from .config import (
    CT_MODEL_PATH,
    CT_THRESHOLD_PATH,
    INPUT_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    CT_TARGET_SPACING,
    CT_WINDOW_MIN_HU,
    CT_WINDOW_MAX_HU,
    CT_BODY_THRESHOLD,
    CT_LUNG_LIKE_MIN,
    CT_LUNG_LIKE_MAX,
    CT_THORACIC_RELATIVE_THRESHOLD,
    CT_THORACIC_ABSOLUTE_THRESHOLD,
    CT_TORSO_PADDING_FRACTION,
    CT_SLICES_PER_PATIENT,
)

try:
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.image import show_cam_on_image
except Exception:
    GradCAMPlusPlus = None
    show_cam_on_image = None


CT_EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=InterpolationMode.BICUBIC
    ),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD
    )
])


class BinaryClassifierOutputTarget:
    def __init__(self, category: int):
        self.category = int(category)

    def __call__(self, model_output):
        logit = model_output.reshape(-1)[0]
        return logit if self.category == 1 else -logit


def load_ct_threshold() -> float:
    if not CT_THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"CT threshold file not found: {CT_THRESHOLD_PATH}"
        )

    with open(CT_THRESHOLD_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    return float(config["selected_threshold"])


def load_ct_model(device: torch.device):
    if not CT_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"CT checkpoint not found: {CT_MODEL_PATH}"
        )

    checkpoint = torch.load(
        CT_MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model_name = checkpoint.get(
        "model_name",
        "mobilenetv4_conv_small"
    )

    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=1
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    return model, checkpoint


def _safe_extract_zip(zip_path: Path, extract_dir: Path) -> None:
    extract_dir = extract_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (extract_dir / member.filename).resolve()

            if extract_dir not in target.parents and target != extract_dir:
                raise ValueError(
                    "Unsafe path detected inside the uploaded ZIP file."
                )

        zf.extractall(extract_dir)


def _find_largest_dicom_series(root_dir: Path):
    candidates = []

    directories = [root_dir] + [
        p for p in root_dir.rglob("*")
        if p.is_dir()
    ]

    for folder in directories:
        try:
            series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(
                str(folder)
            )
        except Exception:
            series_ids = None

        if not series_ids:
            continue

        for series_id in series_ids:
            try:
                file_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
                    str(folder),
                    series_id
                )
            except Exception:
                continue

            if file_names:
                candidates.append(
                    (
                        len(file_names),
                        folder,
                        series_id,
                        list(file_names)
                    )
                )

    if not candidates:
        raise ValueError(
            "No readable DICOM series was found in the uploaded ZIP."
        )

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return candidates[0]


def read_ct_from_uploaded_file(
    uploaded_bytes: bytes,
    uploaded_name: str,
):
    """
    Read either:
    - NIfTI (.nii / .nii.gz)
    - ZIP containing a DICOM study

    Returns:
        SimpleITK image,
        metadata dictionary.
    """
    name_lower = uploaded_name.lower()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        if name_lower.endswith(".zip"):
            zip_path = tmp_dir / uploaded_name
            zip_path.write_bytes(uploaded_bytes)

            extract_dir = tmp_dir / "dicom"
            extract_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            _safe_extract_zip(
                zip_path,
                extract_dir
            )

            (
                slice_count,
                series_dir,
                series_id,
                file_names
            ) = _find_largest_dicom_series(
                extract_dir
            )

            reader = sitk.ImageSeriesReader()
            reader.SetFileNames(
                file_names
            )
            image = reader.Execute()

            source_type = "DICOM ZIP"
            extra = {
                "dicom_series_id": series_id,
                "dicom_slice_count": int(slice_count),
                "dicom_series_directory": str(series_dir),
            }

        elif (
            name_lower.endswith(".nii")
            or name_lower.endswith(".nii.gz")
        ):
            suffix = (
                ".nii.gz"
                if name_lower.endswith(".nii.gz")
                else ".nii"
            )

            nifti_path = tmp_dir / f"uploaded{suffix}"
            nifti_path.write_bytes(
                uploaded_bytes
            )

            image = sitk.ReadImage(
                str(nifti_path)
            )

            source_type = "NIfTI"
            extra = {}

        else:
            raise ValueError(
                "Unsupported CT input. Use .nii, .nii.gz, or a .zip DICOM study."
            )

        # Canonicalize orientation toward the training representation where possible.
        orientation_applied = False
        try:
            image = sitk.DICOMOrient(
                image,
                "LPS"
            )
            orientation_applied = True
        except Exception:
            # Keep readable image even if orientation conversion is unavailable.
            pass

        metadata = {
            "source_type": source_type,
            "original_size": tuple(
                int(v) for v in image.GetSize()
            ),
            "original_spacing": tuple(
                float(v) for v in image.GetSpacing()
            ),
            "orientation_canonicalized_to_lps": orientation_applied,
            **extra,
        }

        # Return a detached SimpleITK image object before temp folder disappears.
        return sitk.Image(image), metadata


def _resample_to_spacing(
    image,
    target_spacing=CT_TARGET_SPACING,
    default_value=-1350.0
):
    original_spacing = np.asarray(
        image.GetSpacing(),
        dtype=np.float64
    )

    original_size = np.asarray(
        image.GetSize(),
        dtype=np.int64
    )

    target = np.asarray(
        target_spacing,
        dtype=np.float64
    )

    new_size = np.rint(
        original_size *
        original_spacing /
        target
    ).astype(np.int64)

    new_size = np.maximum(
        new_size,
        1
    )

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(
        tuple(
            float(v)
            for v in target
        )
    )
    resampler.SetSize(
        [int(v) for v in new_size]
    )
    resampler.SetOutputDirection(
        image.GetDirection()
    )
    resampler.SetOutputOrigin(
        image.GetOrigin()
    )
    resampler.SetTransform(
        sitk.Transform()
    )
    resampler.SetInterpolator(
        sitk.sitkLinear
    )
    resampler.SetDefaultPixelValue(
        float(default_value)
    )

    return resampler.Execute(
        image
    )


def _normalise_hu(volume):
    volume = np.asarray(
        volume,
        dtype=np.float32
    )

    volume = np.clip(
        volume,
        CT_WINDOW_MIN_HU,
        CT_WINDOW_MAX_HU
    )

    volume = (
        volume -
        CT_WINDOW_MIN_HU
    ) / (
        CT_WINDOW_MAX_HU -
        CT_WINDOW_MIN_HU
    )

    return np.clip(
        volume,
        0.0,
        1.0
    )


def _detect_intensity_mode(
    volume
):
    finite = np.asarray(
        volume[
            np.isfinite(volume)
        ],
        dtype=np.float32
    )

    if finite.size == 0:
        raise ValueError(
            "The CT volume contains no finite voxel values."
        )

    source_min = float(
        finite.min()
    )
    source_max = float(
        finite.max()
    )

    # The released TB NIfTI data used in the research were already [0,1].
    looks_prestandardized = (
        source_min >= -0.05
        and source_max <= 1.05
    )

    mode = (
        "pre-standardized [0,1]"
        if looks_prestandardized
        else "HU-like / raw CT"
    )

    return mode, source_min, source_max


def harmonise_uploaded_ct(
    image
):
    original_spacing = tuple(
        float(v)
        for v in image.GetSpacing()
    )

    raw_before = sitk.GetArrayFromImage(
        image
    ).astype(
        np.float32
    )

    (
        intensity_mode,
        source_min,
        source_max
    ) = _detect_intensity_mode(
        raw_before
    )

    is_prestandardized = (
        intensity_mode ==
        "pre-standardized [0,1]"
    )

    needs_resampling = not np.allclose(
        np.asarray(
            original_spacing
        ),
        np.asarray(
            CT_TARGET_SPACING
        ),
        atol=1e-3
    )

    if needs_resampling:
        image = _resample_to_spacing(
            image,
            target_spacing=CT_TARGET_SPACING,
            default_value=(
                0.0
                if is_prestandardized
                else CT_WINDOW_MIN_HU
            )
        )

    volume = sitk.GetArrayFromImage(
        image
    ).astype(
        np.float32
    )

    if is_prestandardized:
        volume = np.clip(
            volume,
            0.0,
            1.0
        )
    else:
        volume = _normalise_hu(
            volume
        )

    return volume, {
        "intensity_mode": intensity_mode,
        "source_min": source_min,
        "source_max": source_max,
        "resampled_to_1mm": bool(
            needs_resampling
        ),
        "processed_spacing": tuple(
            float(v)
            for v in image.GetSpacing()
        ),
        "processed_size": tuple(
            int(v)
            for v in image.GetSize()
        ),
        "processed_depth": int(
            volume.shape[0]
        ),
    }


def _largest_torso_mask(
    slice_norm
):
    image = np.asarray(
        slice_norm,
        dtype=np.float32
    )

    candidate = (
        image >= CT_BODY_THRESHOLD
    )

    candidate = ndimage.binary_opening(
        candidate,
        structure=np.ones(
            (5, 5),
            dtype=bool
        ),
        iterations=1
    )

    labels, n_labels = ndimage.label(
        candidate
    )

    if n_labels == 0:
        return None

    h, w = image.shape
    image_center = np.array(
        [h / 2.0, w / 2.0],
        dtype=np.float64
    )

    best_label = None
    best_score = -np.inf

    for label_id in range(
        1,
        n_labels + 1
    ):
        component = (
            labels == label_id
        )

        area = int(
            component.sum()
        )

        if area < 0.01 * h * w:
            continue

        coords = np.argwhere(
            component
        )

        centroid = coords.mean(
            axis=0
        )

        distance = np.linalg.norm(
            centroid -
            image_center
        )

        normalized_distance = (
            distance /
            max(h, w)
        )

        area_fraction = (
            area /
            float(h * w)
        )

        score = (
            area_fraction -
            0.35 *
            normalized_distance
        )

        if score > best_score:
            best_score = score
            best_label = label_id

    if best_label is None:
        return None

    torso = (
        labels == best_label
    )

    torso = ndimage.binary_dilation(
        torso,
        structure=np.ones(
            (3, 3),
            dtype=bool
        ),
        iterations=1
    )

    torso = ndimage.binary_fill_holes(
        torso
    )

    torso = ndimage.binary_closing(
        torso,
        structure=np.ones(
            (5, 5),
            dtype=bool
        ),
        iterations=1
    )

    return torso.astype(
        bool
    )


def _lung_like_score(
    slice_norm
):
    torso = _largest_torso_mask(
        slice_norm
    )

    if torso is None or torso.sum() < 100:
        return 0.0

    lung_like = (
        (slice_norm >= CT_LUNG_LIKE_MIN)
        & (slice_norm <= CT_LUNG_LIKE_MAX)
        & torso
    )

    return float(
        lung_like.sum() /
        torso.sum()
    )


def select_thoracic_indices(
    volume,
    n_slices=CT_SLICES_PER_PATIENT
):
    depth = int(
        volume.shape[0]
    )

    if depth < n_slices:
        raise ValueError(
            f"The CT has only {depth} axial slices after harmonisation, "
            f"but {n_slices} are required by the trained pipeline."
        )

    scores = np.asarray(
        [
            _lung_like_score(
                volume[z]
            )
            for z in range(depth)
        ],
        dtype=np.float32
    )

    smoothed = ndimage.gaussian_filter1d(
        scores,
        sigma=2.0
    )

    max_score = float(
        smoothed.max()
    )

    if max_score <= 0:
        raise ValueError(
            "A thoracic region could not be identified in this CT."
        )

    threshold = max(
        CT_THORACIC_ABSOLUTE_THRESHOLD,
        CT_THORACIC_RELATIVE_THRESHOLD *
        max_score
    )

    candidate = (
        smoothed >= threshold
    )

    candidate = ndimage.binary_closing(
        candidate,
        structure=np.ones(
            7,
            dtype=bool
        )
    )

    labels, n_labels = ndimage.label(
        candidate
    )

    ranges = []

    for label_id in range(
        1,
        n_labels + 1
    ):
        idx = np.where(
            labels == label_id
        )[0]

        if len(idx):
            ranges.append(
                (
                    len(idx),
                    int(idx[0]),
                    int(idx[-1])
                )
            )

    if not ranges:
        raise ValueError(
            "No continuous thoracic slice range could be identified."
        )

    ranges.sort(
        key=lambda item: item[0],
        reverse=True
    )

    _, start, end = ranges[0]

    if (
        end -
        start +
        1
    ) < n_slices:
        center = int(
            round(
                (start + end) /
                2
            )
        )

        half_width = max(
            n_slices // 2,
            80
        )

        start = max(
            0,
            center -
            half_width
        )

        end = min(
            depth - 1,
            center +
            half_width
        )

    indices = np.rint(
        np.linspace(
            start,
            end,
            n_slices
        )
    ).astype(
        int
    )

    if len(
        np.unique(
            indices
        )
    ) != n_slices:
        center = int(
            np.argmax(
                smoothed
            )
        )

        start = max(
            0,
            min(
                depth -
                n_slices,
                center -
                n_slices // 2
            )
        )

        indices = np.arange(
            start,
            start +
            n_slices,
            dtype=int
        )

    return indices, scores, smoothed


def _square_torso_crop(
    slice_norm
):
    torso = _largest_torso_mask(
        slice_norm
    )

    h, w = slice_norm.shape

    if torso is None or torso.sum() < 100:
        side = min(
            h,
            w
        )
        y0 = (
            h -
            side
        ) // 2
        x0 = (
            w -
            side
        ) // 2

        return slice_norm[
            y0:
            y0 + side,
            x0:
            x0 + side
        ]

    ys, xs = np.where(
        torso
    )

    ymin, ymax = (
        ys.min(),
        ys.max()
    )
    xmin, xmax = (
        xs.min(),
        xs.max()
    )

    center_y = (
        ymin +
        ymax
    ) / 2.0
    center_x = (
        xmin +
        xmax
    ) / 2.0

    bbox_h = (
        ymax -
        ymin +
        1
    )
    bbox_w = (
        xmax -
        xmin +
        1
    )

    side = int(
        np.ceil(
            max(
                bbox_h,
                bbox_w
            ) *
            (
                1.0 +
                2.0 *
                CT_TORSO_PADDING_FRACTION
            )
        )
    )

    side = max(
        side,
        32
    )

    y0 = int(
        round(
            center_y -
            side /
            2
        )
    )
    x0 = int(
        round(
            center_x -
            side /
            2
        )
    )

    y1 = (
        y0 +
        side
    )
    x1 = (
        x0 +
        side
    )

    masked = np.where(
        torso,
        slice_norm,
        0.0
    ).astype(
        np.float32
    )

    padded = np.zeros(
        (
            side,
            side
        ),
        dtype=np.float32
    )

    src_y0 = max(
        y0,
        0
    )
    src_x0 = max(
        x0,
        0
    )
    src_y1 = min(
        y1,
        h
    )
    src_x1 = min(
        x1,
        w
    )

    dst_y0 = (
        src_y0 -
        y0
    )
    dst_x0 = (
        src_x0 -
        x0
    )
    dst_y1 = (
        dst_y0 +
        (
            src_y1 -
            src_y0
        )
    )
    dst_x1 = (
        dst_x0 +
        (
            src_x1 -
            src_x0
        )
    )

    padded[
        dst_y0:
        dst_y1,
        dst_x0:
        dst_x1
    ] = masked[
        src_y0:
        src_y1,
        src_x0:
        src_x1
    ]

    return padded


def prepare_ct_slices(
    volume,
    indices
):
    """
    Reproduce the training-time PNG representation in memory:
    [0,1] -> uint8 grayscale -> bicubic resize 224x224.
    """
    processed_arrays = []
    processed_pil = []

    for z in indices:
        crop = _square_torso_crop(
            volume[
                int(z)
            ]
        )

        crop = np.nan_to_num(
            crop,
            nan=0.0,
            posinf=1.0,
            neginf=0.0
        )

        crop = np.clip(
            crop,
            0.0,
            1.0
        )

        array = np.rint(
            crop *
            255.0
        ).astype(
            np.uint8
        )

        image = Image.fromarray(
            array,
            mode="L"
        )

        image = image.resize(
            (
                INPUT_SIZE,
                INPUT_SIZE
            ),
            resample=Image.Resampling.BICUBIC
        )

        processed_pil.append(
            image
        )

        processed_arrays.append(
            np.asarray(
                image,
                dtype=np.uint8
            )
        )

    return (
        processed_arrays,
        processed_pil
    )


@torch.no_grad()
def predict_ct_slices(
    model,
    processed_pil,
    device,
    batch_size=16
):
    tensors = [
        CT_EVAL_TRANSFORM(
            image
        )
        for image in processed_pil
    ]

    probabilities = []

    for start in range(
        0,
        len(tensors),
        batch_size
    ):
        batch = torch.stack(
            tensors[
                start:
                start +
                batch_size
            ]
        ).to(
            device
        )

        logits = model(
            batch
        ).squeeze(
            1
        )

        probs = torch.sigmoid(
            logits
        )

        probabilities.extend(
            probs.detach()
            .cpu()
            .numpy()
            .tolist()
        )

    return np.asarray(
        probabilities,
        dtype=np.float32
    )


def classify_ct_patient(
    slice_probabilities,
    threshold
):
    patient_probability = float(
        np.mean(
            slice_probabilities
        )
    )

    label = int(
        patient_probability >=
        threshold
    )

    class_name = (
        "Tuberculosis"
        if label == 1
        else "Normal"
    )

    return (
        patient_probability,
        label,
        class_name
    )


def find_last_spatial_conv(
    model,
    sample_tensor
):
    captured = {}
    hooks = []

    for name, module in model.named_modules():
        if isinstance(
            module,
            nn.Conv2d
        ):
            def make_hook(
                layer_name
            ):
                def hook(
                    module,
                    inputs,
                    output
                ):
                    if isinstance(
                        output,
                        torch.Tensor
                    ):
                        captured[
                            layer_name
                        ] = tuple(
                            output.shape
                        )
                return hook

            hooks.append(
                module.register_forward_hook(
                    make_hook(
                        name
                    )
                )
            )

    with torch.no_grad():
        _ = model(
            sample_tensor
        )

    for hook in hooks:
        hook.remove()

    module_lookup = dict(
        model.named_modules()
    )

    valid = []

    for name, shape in captured.items():
        if (
            len(shape) == 4
            and shape[-2] > 1
            and shape[-1] > 1
        ):
            valid.append(
                (
                    name,
                    module_lookup[name],
                    shape
                )
            )

    if not valid:
        raise RuntimeError(
            "No suitable spatial convolution layer was found."
        )

    return valid[-1]


def prepare_xai_tensor(
    processed_array
):
    image = Image.fromarray(
        processed_array.astype(
            np.uint8
        ),
        mode="L"
    )

    rgb = image.convert(
        "RGB"
    )

    rgb_float = (
        np.asarray(
            rgb,
            dtype=np.float32
        ) /
        255.0
    )

    tensor = CT_EVAL_TRANSFORM(
        image
    ).unsqueeze(
        0
    )

    return (
        rgb_float,
        tensor
    )


def generate_ct_gradcam_pp(
    model,
    processed_array,
    target_class,
    device
):
    if GradCAMPlusPlus is None:
        raise RuntimeError(
            "grad-cam is not installed. Run: pip install grad-cam"
        )

    rgb_float, tensor = prepare_xai_tensor(
        processed_array
    )

    tensor = tensor.to(
        device
    )

    _, target_layer, _ = find_last_spatial_conv(
        model,
        tensor
    )

    engine = GradCAMPlusPlus(
        model=model,
        target_layers=[
            target_layer
        ]
    )

    cam = engine(
        input_tensor=tensor,
        targets=[
            BinaryClassifierOutputTarget(
                target_class
            )
        ],
        aug_smooth=False,
        eigen_smooth=False
    )[0]

    cam = np.asarray(
        cam,
        dtype=np.float32
    )

    cam = np.clip(
        cam,
        0.0,
        None
    )

    if cam.max() > 0:
        cam = (
            cam /
            cam.max()
        )

    overlay = show_cam_on_image(
        rgb_float,
        cam,
        use_rgb=True
    )

    return cam, overlay


def generate_ct_binary_scorecam(
    model,
    processed_array,
    target_class,
    device,
    batch_size=32
):
    rgb_float, tensor = prepare_xai_tensor(
        processed_array
    )

    raw = torch.from_numpy(
        rgb_float.transpose(
            2,
            0,
            1
        )
    ).float().to(
        device
    )

    mean = torch.tensor(
        IMAGENET_MEAN,
        device=device
    ).view(
        3,
        1,
        1
    )

    std = torch.tensor(
        IMAGENET_STD,
        device=device
    ).view(
        3,
        1,
        1
    )

    normalized_input = (
        (raw - mean) /
        std
    ).unsqueeze(
        0
    )

    _, target_layer, _ = find_last_spatial_conv(
        model,
        normalized_input
    )

    captured = {}

    def hook_fn(
        module,
        inputs,
        output
    ):
        captured[
            "activation"
        ] = output.detach()

    handle = (
        target_layer
        .register_forward_hook(
            hook_fn
        )
    )

    with torch.no_grad():
        _ = model(
            normalized_input
        )

    handle.remove()

    activation = torch.relu(
        captured[
            "activation"
        ]
    )

    activation = F.interpolate(
        activation,
        size=(
            INPUT_SIZE,
            INPUT_SIZE
        ),
        mode="bilinear",
        align_corners=False
    )[0]

    channel_min = (
        activation
        .flatten(1)
        .min(
            dim=1
        )
        .values[
            :,
            None,
            None
        ]
    )

    channel_max = (
        activation
        .flatten(1)
        .max(
            dim=1
        )
        .values[
            :,
            None,
            None
        ]
    )

    ranges = (
        channel_max -
        channel_min
    )

    valid = (
        ranges[
            :,
            0,
            0
        ] >
        1e-8
    )

    activation = activation[
        valid
    ]
    channel_min = channel_min[
        valid
    ]
    ranges = ranges[
        valid
    ]

    if activation.shape[0] == 0:
        raise RuntimeError(
            "No non-constant Score-CAM activation maps."
        )

    masks = (
        activation -
        channel_min
    ) / (
        ranges +
        1e-8
    )

    weights = []

    with torch.no_grad():
        for start in range(
            0,
            masks.shape[0],
            batch_size
        ):
            batch_masks = masks[
                start:
                start +
                batch_size
            ]

            masked_raw = (
                raw.unsqueeze(
                    0
                ) *
                batch_masks.unsqueeze(
                    1
                )
            )

            masked_normalized = (
                masked_raw -
                mean.unsqueeze(
                    0
                )
            ) / (
                std.unsqueeze(
                    0
                )
            )

            logits = model(
                masked_normalized
            ).reshape(
                -1
            )

            tb_probability = torch.sigmoid(
                logits
            )

            batch_weights = (
                tb_probability
                if int(
                    target_class
                ) == 1
                else
                1.0 -
                tb_probability
            )

            weights.append(
                batch_weights
            )

    weights = torch.cat(
        weights
    )

    cam = (
        weights[
            :,
            None,
            None
        ] *
        masks
    ).sum(
        dim=0
    )

    cam = torch.relu(
        cam
    )

    cam = (
        cam.detach()
        .cpu()
        .numpy()
        .astype(
            np.float32
        )
    )

    cmin = float(
        cam.min()
    )
    cmax = float(
        cam.max()
    )

    if cmax > cmin:
        cam = (
            cam -
            cmin
        ) / (
            cmax -
            cmin
        )
    else:
        cam = np.zeros_like(
            cam,
            dtype=np.float32
        )

    overlay = show_cam_on_image(
        rgb_float,
        cam,
        use_rgb=True
    )

    return cam, overlay


def probability_profile_dataframe(
    indices,
    probabilities
):
    return pd.DataFrame({
        "slice_order": np.arange(
            1,
            len(indices) + 1
        ),
        "z_index": np.asarray(
            indices,
            dtype=int
        ),
        "tb_probability": np.asarray(
            probabilities,
            dtype=float
        )
    })


# ---------------------------------------------------------------------
# Direct CT image-set deployment helpers
# ---------------------------------------------------------------------

def prepare_uploaded_ct_slice_image(image_bytes: bytes):
    """
    Prepare one already-windowed / already-exported CT slice image.

    This pathway is intended for CT PNG/JPG slices that are already visually
    similar to the processed 224x224 grayscale slices used during training.
    HU resampling/windowing cannot be reconstructed from an ordinary PNG/JPG.
    """
    import io

    with Image.open(io.BytesIO(image_bytes)) as image:
        image = image.convert("L")
        image = image.resize(
            (INPUT_SIZE, INPUT_SIZE),
            resample=Image.Resampling.BICUBIC
        )

        array = np.asarray(
            image,
            dtype=np.uint8
        )

    return array, image


def prepare_uploaded_ct_image_set(uploaded_items):
    """
    uploaded_items: iterable of (filename, bytes)

    Returns files sorted by filename so slice order is deterministic.
    """
    prepared = []

    for filename, image_bytes in sorted(
        uploaded_items,
        key=lambda item: item[0].lower()
    ):
        array, pil_image = prepare_uploaded_ct_slice_image(
            image_bytes
        )

        prepared.append({
            "filename": filename,
            "array": array,
            "pil_image": pil_image
        })

    return prepared


def predict_single_ct_image(
    model,
    pil_image,
    device
):
    """
    Slice-level demo prediction only.
    This is not the validated patient-level CT endpoint.
    """
    tensor = CT_EVAL_TRANSFORM(
        pil_image
    ).unsqueeze(0).to(
        device
    )

    with torch.no_grad():
        logit = model(
            tensor
        ).reshape(-1)[0]

        probability = torch.sigmoid(
            logit
        ).item()

    return float(
        probability
    )
