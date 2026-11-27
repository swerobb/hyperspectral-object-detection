from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_DIR
    / "data"
    / "hyperspectral-object-detection-challenge-2026"
    / "data_train"
    / "data_train"
)

IMAGE_DIR = DATA_DIR / "VIS"
ANNOTATION_DIR = DATA_DIR / "Annotations" / "VIS"

MODEL_PATH = PROJECT_DIR / "model.pth"

CLASS_NAMES = [
    "rubik",
    "badminton",
    "apple_plastic",
    "apple",
    "orange",
    "orange_plastic",
    "car_toy",
    "charger_head",
    "table_tennis",
    "egg_wood",
    "egg_plastic",
    "egg",
    "banana",
    "banana_plastic",
    "people",
    "e-bike",
    "car",
    "stone_block"
]

CLASS_TO_ID = {
    class_name: index + 1
    for index, class_name in enumerate(CLASS_NAMES)
}