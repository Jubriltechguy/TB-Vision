
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = PROJECT_ROOT / "models"
RESULT_DIR = PROJECT_ROOT / "results"

XRAY_MODEL_PATH = MODEL_DIR / "xray_mobilenetv4_conv_small_best.pt"
CT_MODEL_PATH = MODEL_DIR / "ct_mobilenetv4_conv_small_best_finetuned.pt"

XRAY_THRESHOLD_PATH = RESULT_DIR / "xray_selected_threshold.json"
CT_THRESHOLD_PATH = RESULT_DIR / "ct_patient_selected_threshold.json"

INPUT_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CT preprocessing settings reproduced from the final implementation.
CT_TARGET_SPACING = (1.0, 1.0, 1.0)
CT_WINDOW_MIN_HU = -1350.0
CT_WINDOW_MAX_HU = 150.0
CT_BODY_THRESHOLD = 0.45
CT_LUNG_LIKE_MIN = 0.22
CT_LUNG_LIKE_MAX = 0.65
CT_THORACIC_RELATIVE_THRESHOLD = 0.35
CT_THORACIC_ABSOLUTE_THRESHOLD = 0.12
CT_TORSO_PADDING_FRACTION = 0.08
CT_SLICES_PER_PATIENT = 64
