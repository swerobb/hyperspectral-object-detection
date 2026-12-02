from pathlib import Path

import matplotlib.pyplot as plt

from hyperspectral_detector.cube import load_hyperspectral_image
from hyperspectral_detector.annotations import load_annotations
from hyperspectral_detector.visualization import plot_spectral_band


# Define directory paths.
project_dir = Path(__file__).resolve().parent

assets_dir = project_dir / "assets"

image_dir = (
    project_dir
    / "data"
    / "hyperspectral-object-detection-challenge-2026"
    / "data_train"
    / "data_train"
    / "VIS"
)

annotation_dir = image_dir.parent / "Annotations" / "VIS"


# Select a sample image.
image_paths = sorted(image_dir.glob("*.png"))

image_path = image_paths[0]

annotation_path = annotation_dir / image_path.with_suffix(".xml").name


# Load the image and annotations.
raw_image, cube = load_hyperspectral_image(image_path)

annotations = load_annotations(annotation_path)


# Verify the loaded data.
print("Selected image:", image_path.name)
print("Raw image shape:", raw_image.shape)
print("Spectral cube shape:", cube.shape)
print("Number of annotations:", len(annotations))

# Generate the raw mosaic visualization.
fig, ax = plt.subplots(figsize=(12, 6))

ax.imshow(raw_image, cmap="gray")

ax.set_title("Raw Hyperspectral Sensor Mosaic")

ax.axis("off")

fig.savefig(
    assets_dir / "raw_mosaic.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)


# Generate the 16-channel spectral visualization.
fig, axes = plt.subplots(4, 4, figsize=(16, 10))

for channel_index in range(16):
    ax = axes.flat[channel_index]

    ax.imshow(cube[:, :, channel_index], cmap="gray")

    ax.set_title(f"Band {channel_index}")

    ax.axis("off")

fig.suptitle("16-Channel Hyperspectral Cube")

fig.tight_layout()

fig.savefig(
    assets_dir / "spectral_bands.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)

# Generate the ground-truth visualization.
channel_index = 14

band = cube[:, :, channel_index]

fig = plot_spectral_band(
    band,
    annotations,
    channel_index,
    colormap="gray"
)

fig.set_size_inches(12, 6)

fig.savefig(
    assets_dir / "ground_truth.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close(fig)