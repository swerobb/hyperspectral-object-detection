from pathlib import Path
from torch.utils.data import DataLoader

from hyperspectral_detector.pytorch_dataset import (
    HyperspectralDetectionDataset
)
from hyperspectral_detector.splits import split_ids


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

#Reorganizes the image tensors and target dictionaries
def collate_fn(batch):
    return tuple(zip(*batch))

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)
print("Number of batches:", len(loader))

batch_iterator = iter(loader)
images, targets = next(batch_iterator)

print("Images in batch:", len(images))
print("Targets in batch:", len(targets))

for image, target in zip(images, targets):
    print("Image shape:", image.shape)
    print("Minimum pixel value:", image.min())
    print("Maximum pixel value:", image.max())
    print("Boxes:", target["boxes"])
    print("Labels:", target["labels"])
    print()

