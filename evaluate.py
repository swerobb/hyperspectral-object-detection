
import argparse
import csv
import hashlib
import subprocess
import sys
from pathlib import Path

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from hyperspectral_detector.model import create_model
from hyperspectral_detector.data_loader import create_dataset
from hyperspectral_detector.experiment_tracker import save_metrics


def get_model_hash(model_path):
    digest = hashlib.sha256()

    with model_path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def get_completed_images(cache_dir, total_images):
    completed = 0

    for path in sorted(cache_dir.glob("chunk_*.pth")):
        _, start, end = path.stem.split("_")

        start = int(start)
        end = int(end)

        if start != completed or not start < end <= total_images:
            raise RuntimeError("Invalid evaluation checkpoint sequence.")

        completed = end

    return completed


def display_progress(completed, total):
    percentage = completed / total
    filled = int(percentage * 30)

    bar = "#" * filled + "-" * (30 - filled)

    print("\n" + "=" * 55)
    print("       HYPERSPECTRAL EVALUATION MANAGER")
    print("=" * 55)
    print(f"Experiment:          {args.experiment}")
    print(f"Model:               {model_path.name}")
    print(f"Dataset split:       {args.split}")
    print(f"Evaluation images:   {total}")
    print(f"Images per session:  {args.session_size}")
    print("-" * 55)
    print(f"Images evaluated:    {completed}")
    print(f"Images remaining:    {total - completed}")
    print(f"Progress: [{bar}] {percentage:.1%}")

    if completed < total:
        end = min(completed + args.session_size, total)
        print(f"Next session:        Images {completed + 1}-{end}")
    else:
        print("Next session:        Calculate global mAP")

    print("=" * 55)


def evaluate_session(dataset, start, end):
    device = torch.device("cpu")

    print("Evaluation device:", device)
    print("Evaluating model:", model_path)

    model = create_model()

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.to(device)
    model.eval()

    records = []

    with torch.no_grad():
        for index in range(start, end):
            image, target = dataset[index]

            image = image.to(device)

            prediction = model([image])[0]

            prediction = {
                key: value.cpu()
                for key, value in prediction.items()
            }

            target = {
                key: value.cpu()
                for key, value in target.items()
                if isinstance(value, torch.Tensor)
            }

            records.append({
                "prediction": prediction,
                "target": target
            })

            print(f"Evaluated image: {index + 1}/{total_images}")

    chunk_path = cache_dir / f"chunk_{start:08d}_{end:08d}.pth"
    temporary_path = chunk_path.with_suffix(".tmp")

    torch.save(records, temporary_path)
    temporary_path.replace(chunk_path)

    print("\nEvaluation session completed.")
    print(f"Images evaluated: {end}/{total_images}")
    print("Predictions saved:", chunk_path)


def calculate_final_metrics():
    metric = MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox"
    )

    for path in sorted(cache_dir.glob("chunk_*.pth")):
        records = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        for record in records:
            metric.update(
                [record["prediction"]],
                [record["target"]]
            )

        del records

    results = metric.compute()

    evaluation_results = {
        "experiment": args.experiment,
        "model": model_path.name,
        "split": args.split,
        "evaluated_images": total_images,
        "map": results["map"].item(),
        "map_50": results["map_50"].item(),
        "map_75": results["map_75"].item()
    }

    already_saved = False

    if evaluation_history_path.exists():
        with evaluation_history_path.open("r", newline="") as file:
            for row in csv.DictReader(file):
                if all(
                    row.get(key) == str(value)
                    for key, value in evaluation_results.items()
                ):
                    already_saved = True
                    break

    if not already_saved:
        save_metrics(
            evaluation_results,
            evaluation_history_path
        )

    print("\n" + "=" * 55)
    print("              EVALUATION COMPLETE")
    print("=" * 55)
    print(f"Experiment:          {args.experiment}")
    print(f"Model:               {model_path.name}")
    print(f"Dataset split:       {args.split}")
    print(f"Images evaluated:    {total_images}")
    print("-" * 55)
    print(f"mAP:                 {evaluation_results['map']:.2%}")
    print(f"mAP@50:              {evaluation_results['map_50']:.2%}")
    print(f"mAP@75:              {evaluation_results['map_75']:.2%}")
    print("=" * 55)

    print("Evaluation results saved:", evaluation_history_path)


parser = argparse.ArgumentParser()

parser.add_argument(
    "--split",
    choices=["train", "val", "test"],
    default="val"
)

parser.add_argument("--max-images", type=int, default=None)
parser.add_argument("--experiment", type=str, required=True)
parser.add_argument("--session-size", type=int, default=50)
parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)

args = parser.parse_args()

if args.session_size <= 0:
    parser.error("--session-size must be greater than zero.")

if args.max_images is not None and args.max_images <= 0:
    parser.error("--max-images must be greater than zero.")

experiment_dir = Path("experiments") / args.experiment
model_path = experiment_dir / "best_model.pth"
evaluation_history_path = experiment_dir / "evaluation_history.csv"

if not model_path.exists():
    parser.error(f"Model not found: {model_path}")

dataset = create_dataset(args.split)

total_images = len(dataset)

if args.max_images is not None:
    total_images = min(args.max_images, total_images)

if total_images == 0:
    parser.error("The evaluation dataset is empty.")

model_hash = get_model_hash(model_path)

cache_dir = (
    experiment_dir
    / "standalone_evaluation"
    / f"{args.split}_{total_images}_{model_hash}"
)

cache_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    if args.worker:
        completed = get_completed_images(cache_dir, total_images)

        if completed < total_images:
            end = min(completed + args.session_size, total_images)
            evaluate_session(dataset, completed, end)
        else:
            calculate_final_metrics()

        sys.exit(0)

    del dataset

    while True:
        completed = get_completed_images(cache_dir, total_images)

        display_progress(completed, total_images)

        choice = input("\nContinue? [y/n]: ").strip().lower()

        if choice == "n":
            print("Evaluation paused. Progress saved.")
            break

        if choice != "y":
            print("Please enter y or n.")
            continue

        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--experiment", args.experiment,
            "--split", args.split,
            "--session-size", str(args.session_size),
            "--worker"
        ]

        if args.max_images is not None:
            command.extend([
                "--max-images", str(args.max_images)
            ])

        try:
            result = subprocess.run(command)
        except KeyboardInterrupt:
            print("\nEvaluation interrupted. Saved progress retained.")
            break

        if result.returncode != 0:
            print("Evaluation session failed.")
            break

        if completed == total_images:
            break

        print("\nSession completed successfully.")
        print("Allow your Mac to cool down before continuing.")
