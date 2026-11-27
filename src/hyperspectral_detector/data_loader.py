from hyperspectral_detector.config import (
    IMAGE_DIR,
    ANNOTATION_DIR,
    CLASS_TO_ID
)

from hyperspectral_detector.splits import split_ids
from hyperspectral_detector.pytorch_dataset import (
    HyperspectralDetectionDataset
)


def create_dataset(split):

    image_ids = sorted(
        path.stem
        for path in IMAGE_DIR.glob("*.png")
        if (ANNOTATION_DIR / f"{path.stem}.xml").is_file()
    )

    splits = split_ids(
        image_ids,
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42
    )

    return HyperspectralDetectionDataset(
        image_dir=IMAGE_DIR,
        annotation_dir=ANNOTATION_DIR,
        image_ids=splits[split],
        class_to_id=CLASS_TO_ID
    )