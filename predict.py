import webbrowser
import tempfile
import argparse
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from hyperspectral_detector.model import create_model
from hyperspectral_detector.data_loader import create_dataset
from hyperspectral_detector.config import CLASS_TO_ID
from hyperspectral_detector.preprocessing import prepare_image


parser = argparse.ArgumentParser()

parser.add_argument("--experiment", type=str, default="full_dataset")
parser.add_argument("--split", choices=["train", "val", "test"], default="test")
parser.add_argument("--index", type=int, default=0)
parser.add_argument("--count", type=int, default=1)
parser.add_argument("--indices", type=int, nargs="+", default=None)
parser.add_argument("--channel", type=int, choices=range(16), default=0)
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--image", type=Path, default=None)
parser.add_argument("--save", type=Path, default=None)

args = parser.parse_args()

if args.count < 1:
    parser.error("--count must be at least 1.")

if not 0 <= args.threshold <= 1:
    parser.error("--threshold must be between 0 and 1.")


# Load the trained model
model_path = (
    Path("experiments")
    / args.experiment
    / "best_model.pth"
)

model = create_model()

model.load_state_dict(
    torch.load(
        model_path,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("Model loaded:", model_path)


# Convert class IDs to class names
id_to_class = {
    class_id: class_name
    for class_name, class_id in CLASS_TO_ID.items()
}


# Draw bounding boxes
def draw_boxes(ax, boxes, labels, color, scores=None):

    for index, (box, label) in enumerate(zip(boxes, labels)):

        if scores is not None:
            score = scores[index].item()

            if score < args.threshold:
                continue

        xmin, ymin, xmax, ymax = box.tolist()

        class_name = id_to_class[label.item()]

        rectangle = Rectangle(
            (xmin, ymin),
            xmax - xmin,
            ymax - ymin,
            linewidth=1.5,
            edgecolor=color,
            facecolor="none"
        )

        ax.add_patch(rectangle)

        text = class_name

        if scores is not None:
            text = f"{class_name}: {score:.1%}"

        ax.text(
            xmin,
            ymin,
            text,
            color="white",
            fontsize=8,
            bbox={
                "facecolor": color,
                "alpha": 0.8,
                "edgecolor": "none",
                "pad": 2
            }
        )


# Select images
if args.image is not None:

    indices = [None]
    dataset = None

else:

    dataset = create_dataset(args.split)

    if args.indices is not None:
        indices = args.indices

    else:
        indices = list(
            range(args.index, args.index + args.count)
        )

    if any(index < 0 or index >= len(dataset) for index in indices):
        parser.error("One or more image indices are outside the dataset.")


# Create visualization grid
fig, axes = plt.subplots(
    len(indices),
    2,
    figsize=(12, max(4, len(indices) * 3)),
    squeeze=False,
    layout="constrained"
)

fig.suptitle(
    f"Hyperspectral Object Detection — Band {args.channel + 1}",
    fontsize=16,
    fontweight="bold"
)


# Process each image individually
for row, index in enumerate(indices):

    if args.image is not None:
        image = prepare_image(args.image)
        target = None
        image_name = args.image.name

    else:
        image, target = dataset[index]
        image_name = f"Image {index}"

    # Generate predictions
    with torch.no_grad():
        predictions = model([image])[0]

    spectral_band = image[args.channel].cpu().numpy()

    left = axes[row, 0]
    right = axes[row, 1]

    left.imshow(spectral_band, cmap="gray")
    right.imshow(spectral_band, cmap="gray")

    left.axis("off")
    right.axis("off")

    # Ground truth
    if target is not None:

        draw_boxes(
            left,
            target["boxes"],
            target["labels"],
            color="green"
        )

        left.set_title(f"{image_name} — Ground Truth")

    else:
        left.set_title(f"{image_name} — Input")

    # Model predictions
    draw_boxes(
        right,
        predictions["boxes"],
        predictions["labels"],
        color="red",
        scores=predictions["scores"]
    )

    right.set_title(f"{image_name} — Predictions")

    detection_count = (
        predictions["scores"] >= args.threshold
    ).sum().item()

    print(f"{image_name} | Detections: {detection_count}")


# Save visualization
if args.save is not None:

    args.save.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        args.save,
        dpi=300,
        bbox_inches="tight"
    )

    print("Visualization saved:", args.save)


# Create a local scrollable visualization
output_dir = Path(tempfile.mkdtemp(prefix="hyperspectral_"))

image_path = output_dir / "predictions.png"
html_path = output_dir / "predictions.html"

fig.savefig(image_path, dpi=150, bbox_inches="tight")

plt.close(fig)

html_path.write_text("""
<!DOCTYPE html>
<html>
<head>
    <title>Hyperspectral Object Detection</title>
    <style>
        body {
            margin: 0;
            background: #ffffff;
            overflow-y: auto;
        }

        img {
            display: block;
            width: 100%;
            max-width: 1400px;
            height: auto;
            margin: auto;
        }
    </style>
</head>
<body>
    <img src="predictions.png">
</body>
</html>
""", encoding="utf-8")

webbrowser.open(html_path.as_uri())