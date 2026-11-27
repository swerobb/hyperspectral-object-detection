import argparse
import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from hyperspectral_detector.model import create_model
from hyperspectral_detector.data_loader import create_dataset
from hyperspectral_detector.config import MODEL_PATH

# Prepare validation dataset
parser = argparse.ArgumentParser()

parser.add_argument("--split", choices=["val", "test"], default="val")
parser.add_argument("--max-images", type=int, default=None)

args = parser.parse_args()

dataset = create_dataset(args.split)


# Load saved model
model = create_model()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Initialize evaluation metric
metric = MeanAveragePrecision(
    box_format="xyxy",
    iou_type="bbox"
)

max_images = args.max_images

if max_images is None:
    max_images = len(dataset)

# Evaluate validation images
with torch.no_grad():

    for index in range(min(max_images, len(dataset))):

        image, target = dataset[index]
        predictions = model([image])

        metric.update(predictions, [target])

        print("Evaluated image:", index + 1)

# Calculate evaluation results
results = metric.compute()

print("mAP:", results["map"].item())
print("mAP@50:", results["map_50"].item())
print("mAP@75:", results["map_75"].item())