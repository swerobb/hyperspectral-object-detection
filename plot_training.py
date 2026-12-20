import csv
import matplotlib.pyplot as plt

import argparse
from pathlib import Path

from torch import layout

parser = argparse.ArgumentParser()
parser.add_argument("--experiment", type=str, required=True)
args = parser.parse_args()

experiment_dir = Path("experiments") / args.experiment
history_path = experiment_dir / "training_history.csv"
plot_path = experiment_dir / "training_plot.png"


with open(history_path, "r") as file:
    rows = list(csv.DictReader(file))

epochs = [int(row["epoch"]) for row in rows]
train_map = [float(row["train_map"]) * 100 for row in rows]
val_map = [float(row["val_map"]) * 100 for row in rows]

latest = rows[-1]
best = max(rows, key=lambda row: float(row["val_map"]))

gap = float(latest["train_map"]) - float(latest["val_map"])

fig, axes = plt.subplots(
    3, 1,
    figsize=(10, 8),
    layout="constrained",
    gridspec_kw={"height_ratios": [3, 2, 4]}
)

fig.suptitle("Hyperspectral Object Detection — Training Dashboard",
             fontsize=18, fontweight="bold")

# Training and validation mAP
axes[0].plot(epochs, train_map, marker="o", label="Training mAP")
axes[0].plot(epochs, val_map, marker="o", label="Validation mAP")

axes[0].axvline(
    int(best["epoch"]),
    color="green",
    linestyle="--",
    label="Best epoch"
)

axes[0].set_title("Model Performance")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("mAP (%)")
axes[0].set_ylim(0, 100)
axes[0].set_xticks(epochs)
axes[0].legend()
axes[0].grid(alpha=0.3)

# Average training loss
loss_rows = [row for row in rows if row.get("average_loss")]

axes[1].plot(
    [int(row["epoch"]) for row in loss_rows],
    [float(row["average_loss"]) for row in loss_rows],
    marker="o",
    color="red"
)

axes[1].set_title("Average Training Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].set_xticks(epochs)
axes[1].grid(alpha=0.3)

# Performance summary
axes[2].axis("off")

summary = [
    ["Current epoch", latest["epoch"]],
    ["Best recorded epoch", best["epoch"]],
    ["Training images", latest["training_images"]],
    ["Validation images", latest["validation_images"]],
    ["Training mAP", f"{float(latest['train_map']):.2%}"],
    ["Validation mAP", f"{float(latest['val_map']):.2%}"],
    ["Validation mAP@50", f"{float(latest['val_map_50']):.2%}"],
    ["Validation mAP@75", f"{float(latest['val_map_75']):.2%}"],
    ["Best recorded validation mAP", f"{float(best['val_map']):.2%}"],
    ["Generalization gap", f"{gap * 100:.2f} pp"],
    ["Average loss", f"{float(latest['average_loss']):.4f}" if latest.get("average_loss") else "Not recorded"],
    ["Epoch duration (seconds)",f"{float(latest['epoch_duration']):.2f}" if latest.get("epoch_duration") else "Not recorded"],
    ["Batch size", latest.get("batch_size") or "Not recorded"],
    ["Accumulation steps", latest.get("accumulation_steps") or "Not recorded"],
    ["Effective batch size", latest.get("effective_batch_size") or "Not recorded"],
    ["Learning rate", latest.get("learning_rate") or "Not recorded"]
]

table = axes[2].table(
    cellText=summary,
    colLabels=["Metric", "Value"],
    cellLoc="left",
    colWidths=[0.60, 0.40],
    bbox=[0, 0, 1, 1]
)

table.auto_set_font_size(True)
table.set_fontsize(9)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.8)

plt.savefig(plot_path, dpi=300, bbox_inches="tight")
plt.show()