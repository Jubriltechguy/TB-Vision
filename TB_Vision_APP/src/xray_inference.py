
from pathlib import Path
import json
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode
import timm

from .config import (
    XRAY_MODEL_PATH,
    XRAY_THRESHOLD_PATH,
    INPUT_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

try:
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.image import show_cam_on_image
except Exception:
    GradCAMPlusPlus = None
    show_cam_on_image = None


EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=InterpolationMode.BICUBIC
    ),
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


def load_threshold() -> float:
    if not XRAY_THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Threshold file not found: {XRAY_THRESHOLD_PATH}"
        )

    with open(XRAY_THRESHOLD_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    return float(config["selected_threshold"])


def load_xray_model(device: torch.device):
    if not XRAY_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"X-ray checkpoint not found: {XRAY_MODEL_PATH}"
        )

    checkpoint = torch.load(
        XRAY_MODEL_PATH,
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


def prepare_image(image: Image.Image):
    rgb = image.convert("RGB")

    resized = rgb.resize(
        (INPUT_SIZE, INPUT_SIZE),
        resample=Image.Resampling.BICUBIC
    )

    rgb_float = np.asarray(
        resized,
        dtype=np.float32
    ) / 255.0

    tensor = EVAL_TRANSFORM(
        rgb
    ).unsqueeze(0)

    return rgb, resized, rgb_float, tensor


@torch.no_grad()
def predict_probability(
    model,
    tensor,
    device
):
    tensor = tensor.to(device)

    logit = model(
        tensor
    ).reshape(-1)[0]

    probability = torch.sigmoid(
        logit
    ).item()

    return float(probability)


def find_last_spatial_conv(
    model,
    sample_tensor
):
    captured = {}
    hooks = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            def make_hook(layer_name):
                def hook(module, inputs, output):
                    if isinstance(output, torch.Tensor):
                        captured[layer_name] = tuple(output.shape)
                return hook

            hooks.append(
                module.register_forward_hook(
                    make_hook(name)
                )
            )

    with torch.no_grad():
        _ = model(sample_tensor)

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
                (name, module_lookup[name], shape)
            )

    if not valid:
        raise RuntimeError(
            "No suitable spatial convolution layer was found."
        )

    return valid[-1]


def generate_gradcam_pp(
    model,
    tensor,
    rgb_float,
    target_class,
    device
):
    if GradCAMPlusPlus is None:
        raise RuntimeError(
            "grad-cam is not installed. Run: pip install grad-cam"
        )

    tensor = tensor.to(device)

    _, target_layer, _ = find_last_spatial_conv(
        model,
        tensor
    )

    cam_engine = GradCAMPlusPlus(
        model=model,
        target_layers=[target_layer]
    )

    grayscale_cam = cam_engine(
        input_tensor=tensor,
        targets=[
            BinaryClassifierOutputTarget(
                target_class
            )
        ],
        aug_smooth=False,
        eigen_smooth=False
    )[0]

    grayscale_cam = np.asarray(
        grayscale_cam,
        dtype=np.float32
    )

    grayscale_cam = np.clip(
        grayscale_cam,
        0.0,
        None
    )

    if grayscale_cam.max() > 0:
        grayscale_cam = (
            grayscale_cam /
            grayscale_cam.max()
        )

    overlay = show_cam_on_image(
        rgb_float,
        grayscale_cam,
        use_rgb=True
    )

    return grayscale_cam, overlay


def generate_binary_scorecam(
    model,
    rgb_float,
    target_class,
    device,
    batch_size=32
):
    raw = torch.from_numpy(
        rgb_float.transpose(2, 0, 1)
    ).float().to(device)

    mean = torch.tensor(
        IMAGENET_MEAN,
        device=device
    ).view(3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        device=device
    ).view(3, 1, 1)

    normalized_input = (
        (raw - mean) / std
    ).unsqueeze(0)

    _, target_layer, _ = find_last_spatial_conv(
        model,
        normalized_input
    )

    captured = {}

    def hook_fn(module, inputs, output):
        captured["activation"] = output.detach()

    handle = target_layer.register_forward_hook(
        hook_fn
    )

    with torch.no_grad():
        _ = model(normalized_input)

    handle.remove()

    activation = torch.relu(
        captured["activation"]
    )

    activation = F.interpolate(
        activation,
        size=(INPUT_SIZE, INPUT_SIZE),
        mode="bilinear",
        align_corners=False
    )[0]

    channel_min = activation.flatten(1).min(
        dim=1
    ).values[:, None, None]

    channel_max = activation.flatten(1).max(
        dim=1
    ).values[:, None, None]

    ranges = channel_max - channel_min

    valid = (
        ranges[:, 0, 0] > 1e-8
    )

    activation = activation[valid]
    channel_min = channel_min[valid]
    ranges = ranges[valid]

    if activation.shape[0] == 0:
        raise RuntimeError(
            "No non-constant Score-CAM feature maps were found."
        )

    masks = (
        activation - channel_min
    ) / (
        ranges + 1e-8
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
                start + batch_size
            ]

            masked_raw = (
                raw.unsqueeze(0) *
                batch_masks.unsqueeze(1)
            )

            masked_normalized = (
                masked_raw -
                mean.unsqueeze(0)
            ) / (
                std.unsqueeze(0)
            )

            logits = model(
                masked_normalized
            ).reshape(-1)

            tb_prob = torch.sigmoid(
                logits
            )

            batch_weights = (
                tb_prob
                if int(target_class) == 1
                else 1.0 - tb_prob
            )

            weights.append(
                batch_weights
            )

    weights = torch.cat(
        weights
    )

    cam = (
        weights[:, None, None] *
        masks
    ).sum(dim=0)

    cam = torch.relu(
        cam
    ).detach().cpu().numpy().astype(
        np.float32
    )

    cmin = float(cam.min())
    cmax = float(cam.max())

    if cmax > cmin:
        cam = (
            cam - cmin
        ) / (
            cmax - cmin
        )
    else:
        cam = np.zeros_like(
            cam,
            dtype=np.float32
        )

    if show_cam_on_image is None:
        overlay = None
    else:
        overlay = show_cam_on_image(
            rgb_float,
            cam,
            use_rgb=True
        )

    return cam, overlay


def classify_xray(
    probability: float,
    threshold: float
):
    label = int(
        probability >= threshold
    )

    class_name = (
        "Tuberculosis"
        if label == 1
        else "Normal"
    )

    return label, class_name
