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

val_dataset = HyperspectralDetectionDataset(
    image_dir=image_dir,
    annotation_dir=annotation_dir,
    image_ids=splits["val"],
    class_to_id=class_to_id
)

test_dataset = HyperspectralDetectionDataset(
    image_dir=image_dir,
    annotation_dir=annotation_dir,
    image_ids=splits["test"],
    class_to_id=class_to_id
)

# Reorganizes the image tensors and target dictionaries
def collate_fn(batch):
    return tuple(zip(*batch))


loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    collate_fn=collate_fn
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False,
    collate_fn=collate_fn
)
print("Training images:", len(dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))

print("Training batches:", len(loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))

val_images, val_targets = next(iter(val_loader))

print("Validation images in batch:", len(val_images))
print("Validation targets in batch:", len(val_targets))
print("Validation image shape:", val_images[0].shape)

test_images, test_targets = next(iter(test_loader))
print("Testing images in batch:", len(test_images))
print("Testing targets in batch:", len(test_targets))
print("Test image shape:", test_images[0].shape)

global_min = float("inf")
global_max = float("-inf")
images_processed = 0

total_boxes = 0
invalid_boxes = 0

#Target validation counters
invalid_labels = 0
mismatched_targets = 0
empty_targets = 0

for images, targets in loader:
    for image, target in zip(images, targets):

        # Pixel range inspection
        global_min = min(global_min, image.min().item())
        global_max = max(global_max, image.max().item())

        # Extract image dimensions
        channels, height, width = image.shape

        # NEW: Extract boxes and labels
        boxes = target["boxes"]
        labels = target["labels"]

        # NEW: Check that every box has a corresponding label
        if len(boxes) != len(labels):
            mismatched_targets += 1

        # NEW: Count images without bounding boxes
        if len(boxes) == 0:
            empty_targets += 1

        # NEW: Validate class IDs
        for label in labels:
            if label.item() < 1 or label.item() > 18:
                invalid_labels += 1

        # Bounding box validation
        for box in boxes:
            xmin, ymin, xmax, ymax = box.tolist()

            total_boxes += 1

            if (
                xmin < 0
                or ymin < 0
                or xmax > width
                or ymax > height
                or xmax <= xmin
                or ymax <= ymin
            ):
                invalid_boxes += 1
                print("Invalid box:", box)
                print("Image dimensions:", height, width)

        # Progress tracking
        images_processed += 1

        if images_processed % 100 == 0:
            print("Images processed:", images_processed)

print("Total images processed:", images_processed)
print("Training dataset minimum:", global_min)
print("Training dataset maximum:", global_max)
print("Total bounding boxes:", total_boxes)
print("Invalid bounding boxes:", invalid_boxes)

#Target validation results
print("Invalid class labels:", invalid_labels)
print("Mismatched targets:", mismatched_targets)
print("Empty targets:", empty_targets)