from pathlib import Path
from hyperspectral_detector.splits import split_ids
from hyperspectral_detector.annotations import load_annotations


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

image_ids = {
    path.stem
    for path in image_dir.glob("*.png")
}

annotation_ids = {
    path.stem
    for path in annotation_dir.glob("*.xml")
}

usable_ids = sorted(image_ids & annotation_ids)

splits = split_ids(
    usable_ids,
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42
)

print("Total usable images:", len(usable_ids))
print("Training images:", len(splits["train"]))
print("Validation images:", len(splits["val"]))
print("Test images:", len(splits["test"]))

def get_classes(image_ids):
    classes = set()

    for image_id in image_ids:
        annotation_path = annotation_dir / f"{image_id}.xml"
        annotations = load_annotations(annotation_path)

        for annotation in annotations:
            classes.add(annotation["label"])

    return classes

all_classes = get_classes(usable_ids)

for split_name in ["train", "val", "test"]:
    split_classes = get_classes(splits[split_name])
    missing_classes = all_classes - split_classes

    print(f"\n{split_name.upper()}")
    print("Number of classes:", len(split_classes))
    print("Missing classes:", sorted(missing_classes))