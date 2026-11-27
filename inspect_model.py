from pathlib import Path
import torch

from hyperspectral_detector.model import create_model
from hyperspectral_detector.pytorch_dataset import (
    HyperspectralDetectionDataset
)
from hyperspectral_detector.splits import split_ids

print("CUDA available:", torch.cuda.is_available())
print("MPS available:", torch.backends.mps.is_available())

project_dir = Path(__file__).resolve().parent

image_dir = (
    project_dir
    / "data"
    / "hyperspectral-object-detection-challenge-2026"
    / "data_train"
    / "data_train"
    / "VIS"
)

annotation_dir = (
    project_dir
    / "data"
    / "hyperspectral-object-detection-challenge-2026"
    / "data_train"
    / "data_train"
    / "Annotations"
    / "VIS"
)

class_names = [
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

class_to_id = {
    class_name: index + 1
    for index, class_name in enumerate(class_names)
}

image_ids = sorted(
    path.stem
    for path in image_dir.glob("*.png")
    if (annotation_dir / f"{path.stem}.xml").is_file()
)

splits = split_ids(
    image_ids,
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42
)

dataset = HyperspectralDetectionDataset(
    image_dir=image_dir,
    annotation_dir=annotation_dir,
    image_ids=splits["train"],
    class_to_id=class_to_id
)

# Create the neural network
model = create_model()

print("Input channels:", model.backbone.body.conv1.in_channels)
print("Output classes:", model.roi_heads.box_predictor.cls_score.out_features)

# Retrieve one preprocessed training image
image, target = dataset[0]

print("Input image shape:", image.shape)

# Configure the model for prediction
model.eval()

# Perform the forward pass
with torch.no_grad():
    predictions = model([image])

# Inspect the predictions
print("Predicted boxes:", predictions[0]["boxes"])
print("Predicted labels:", predictions[0]["labels"])
print("Confidence scores:", predictions[0]["scores"])