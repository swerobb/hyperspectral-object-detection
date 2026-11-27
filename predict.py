import argparse
from pathlib import Path
import torch
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from hyperspectral_detector.model import create_model
from hyperspectral_detector.data_loader import create_dataset
from hyperspectral_detector.config import CLASS_TO_ID, MODEL_PATH
from hyperspectral_detector.preprocessing import prepare_image

parser = argparse.ArgumentParser()

parser.add_argument("--index", type=int, default=0)
parser.add_argument("--channel", type=int, choices=range(16), default=0)
parser.add_argument("--threshold", type=float, default=0.0)
parser.add_argument("--image", type=Path, default=None)


args = parser.parse_args()

# Load the model
model = create_model()

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("Model loaded successfully.")

# Prepare validation dataset
if args.image is not None:

    image = prepare_image(args.image)

else:

    dataset = create_dataset("val")
    image, target = dataset[args.index]

# Generate predictions
with torch.no_grad():
    predictions = model([image])

print("Image shape:", image.shape)
print("Number of predictions:", len(predictions[0]["boxes"]))
print("First five boxes:", predictions[0]["boxes"][:5])
print("First five labels:", predictions[0]["labels"][:5])
print("First five scores:", predictions[0]["scores"][:5])

# Convert class IDs to class names
id_to_class = {
    class_id: class_name
    for class_name, class_id in CLASS_TO_ID.items()
}

# Visualize predictions
fig, ax = plt.subplots(figsize=(12, 6))

ax.imshow(image[args.channel].numpy(), cmap="gray")

for box, label, score in zip(
    predictions[0]["boxes"],
    predictions[0]["labels"],
    predictions[0]["scores"]
):
    if score.item() < args.threshold:
        continue
    xmin, ymin, xmax, ymax = box.tolist()

    rectangle = Rectangle(
        (xmin, ymin),
        xmax - xmin,
        ymax - ymin,
        linewidth=1,
        edgecolor="red",
        facecolor="none"
    )

    ax.add_patch(rectangle)

    class_name = id_to_class[label.item()]

    ax.text(
        xmin,
        ymin,
        f"{class_name}: {score.item():.2f}",
        color="red",
        fontsize=8
    )

ax.set_title("Model Predictions")
plt.show()