
import argparse
import csv
import time
import torch

from pathlib import Path
from torch.utils.data import DataLoader, Subset

from hyperspectral_detector.model import create_model
from hyperspectral_detector.data_loader import create_dataset
from hyperspectral_detector.evaluation import (
    evaluate_model,
    evaluate_session
)
from hyperspectral_detector.experiment_tracker import save_metrics


# Device configuration
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print("Training device:", device)


# Command-line arguments
parser = argparse.ArgumentParser()

parser.add_argument("--epochs", type=int, default=1)
parser.add_argument("--additional-epochs", type=int, default=None)
parser.add_argument("--max-batches", type=int, default=None)
parser.add_argument("--subset-size", type=int, default=None)
parser.add_argument("--validation-size", type=int, default=20)
parser.add_argument("--batch-size", type=int, default=2)
parser.add_argument("--accumulation-steps", type=int, default=1)
parser.add_argument("--session-size", type=int, default=None)
parser.add_argument("--patience", type=int, default=5)
parser.add_argument("--resume", action="store_true")
parser.add_argument("--experiment", type=str, required=True)

args = parser.parse_args()


# Validate arguments
for name in [
    "epochs",
    "additional_epochs",
    "max_batches",
    "subset_size",
    "validation_size",
    "batch_size",
    "accumulation_steps",
    "session_size",
    "patience"
]:

    value = getattr(args, name)

    if value is not None and value <= 0:
        parser.error(
            f"{name} must be greater than zero."
        )


effective_batch_size = (
    args.batch_size * args.accumulation_steps
)

if args.session_size is not None:

    if args.session_size % effective_batch_size != 0:
        parser.error(
            "Session size must be divisible "
            "by effective batch size."
        )

    if args.max_batches is not None:
        parser.error(
            "Do not combine --session-size with --max-batches."
        )


# Experiment paths
experiment_dir = Path("experiments") / args.experiment

experiment_dir.mkdir(
    parents=True,
    exist_ok=True
)

checkpoint_path = experiment_dir / "checkpoint.pth"
best_model_path = experiment_dir / "best_model.pth"
history_path = experiment_dir / "training_history.csv"
model_path = experiment_dir / "model.pth"

evaluation_cache = experiment_dir / "evaluation_cache"


if checkpoint_path.exists() and not args.resume:

    parser.error(
        "Experiment already exists. Use --resume "
        "or a new experiment name."
    )


if args.resume and not checkpoint_path.exists():

    parser.error(
        "No checkpoint found for this experiment."
    )


# Prepare datasets
dataset = create_dataset("train")
val_dataset = create_dataset("val")

val_dataset = Subset(
    val_dataset,
    range(min(args.validation_size, len(val_dataset)))
)

if args.subset_size is not None:

    dataset = Subset(
        dataset,
        range(min(args.subset_size, len(dataset)))
    )


if len(dataset) == 0 or len(val_dataset) == 0:

    parser.error(
        "Training and validation datasets cannot be empty."
    )


def collate_fn(batch):

    return tuple(zip(*batch))


total_batches = (
    len(dataset) + args.batch_size - 1
) // args.batch_size


if args.max_batches is not None:

    total_batches = min(
        total_batches,
        args.max_batches
    )


# Display training configuration
print("Training images:", len(dataset))
print("Validation images:", len(val_dataset))
print("Training batches:", total_batches)
print("Batch size:", args.batch_size)
print("Accumulation steps:", args.accumulation_steps)
print("Effective batch size:", effective_batch_size)
print("Session size:", args.session_size)
print("Early stopping patience:", args.patience)


# Create model
model = create_model().to(device)

model.train()


# Optimizer
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.005,
    momentum=0.9,
    weight_decay=0.0005
)


# Training state
start_epoch = 0
start_batch = 0

epoch_order = None
epoch_losses = []

elapsed_epoch_time = 0.0

best_val_map = -1.0
epochs_without_improvement = 0


# Resume previous training
if args.resume:

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    # Keep validation consistent throughout an experiment
    saved_validation_images = checkpoint.get(
        "validation_images", 20
    )

    if saved_validation_images != len(val_dataset):

        parser.error(
            "Cannot change validation dataset size when "
            "resuming an experiment. Create a new experiment."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_epoch = checkpoint["epoch"]

    start_batch = checkpoint.get(
        "next_batch", 0
    )

    epoch_order = checkpoint.get(
        "epoch_order", None
    )

    epoch_losses = checkpoint.get(
        "epoch_losses", []
    )

    elapsed_epoch_time = checkpoint.get(
        "elapsed_epoch_time", 0.0
    )

    best_val_map = checkpoint.get(
        "best_val_map", -1.0
    )

    epochs_without_improvement = checkpoint.get(
        "epochs_without_improvement", 0
    )


    # Prevent configuration changes during unfinished epochs
    if start_batch > 0 or epoch_order is not None:

        if checkpoint.get("training_images") != len(dataset):

            parser.error(
                "Cannot change dataset size during "
                "an unfinished epoch."
            )

        if checkpoint.get("batch_size") != args.batch_size:

            parser.error(
                "Cannot change batch size during "
                "an unfinished epoch."
            )

        if (
            checkpoint.get("accumulation_steps")
            != args.accumulation_steps
        ):

            parser.error(
                "Cannot change accumulation steps "
                "during an unfinished epoch."
            )

        if checkpoint.get("total_batches") != total_batches:

            parser.error(
                "Cannot change total batches during "
                "an unfinished epoch."
            )


    # Restore random number generator states
    if "cpu_rng_state" in checkpoint:

        torch.set_rng_state(
            checkpoint["cpu_rng_state"]
        )

    if device.type == "mps" and "mps_rng_state" in checkpoint:

        torch.mps.set_rng_state(
            checkpoint["mps_rng_state"]
        )

    del checkpoint

    print("Resuming from epoch:", start_epoch + 1)

    if start_batch < total_batches:

        print("Resuming from batch:", start_batch + 1)

    else:

        print("Training complete. Resuming evaluation.")


# Save checkpoints safely
def save_checkpoint(
    completed_epochs,
    next_batch=0,
    saved_order=None,
    saved_losses=None,
    saved_duration=0.0
):

    state = {
        "epoch": completed_epochs,

        "next_batch": next_batch,
        "epoch_order": saved_order,

        "epoch_losses": (
            saved_losses
            if saved_losses is not None
            else []
        ),

        "elapsed_epoch_time": saved_duration,

        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),

        "best_val_map": best_val_map,

        "epochs_without_improvement":
            epochs_without_improvement,

        "training_images": len(dataset),
        "validation_images": len(val_dataset),

        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "total_batches": total_batches,

        "cpu_rng_state": torch.get_rng_state()
    }

    if device.type == "mps":

        state["mps_rng_state"] = (
            torch.mps.get_rng_state()
        )


    temporary_path = checkpoint_path.with_suffix(".tmp")

    torch.save(
        state,
        temporary_path
    )

    temporary_path.replace(checkpoint_path)


# Establish baseline for older checkpoints
if args.resume and best_val_map == -1.0 and start_epoch > 0:

    baseline_metrics = evaluate_model(
        model,
        val_dataset,
        device
    )

    best_val_map = baseline_metrics["map"]

    torch.save(
        model.state_dict(),
        best_model_path
    )

    print("Baseline validation mAP:", best_val_map)

    model.train()


# Determine total epochs
num_epochs = args.epochs

if args.additional_epochs is not None:

    num_epochs = (
        start_epoch + args.additional_epochs
    )


# Track images processed during this session
session_images = 0


# Training loop
for epoch in range(start_epoch, num_epochs):

    epoch_start = time.perf_counter()


    # Generate shuffled image order for a new epoch
    if epoch_order is None:

        epoch_order = torch.randperm(
            len(dataset)
        ).tolist()

        epoch_losses = []

        elapsed_epoch_time = 0.0

        start_batch = 0


    # Select unprocessed training images
    first_image = start_batch * args.batch_size

    last_image = min(
        total_batches * args.batch_size,
        len(dataset)
    )

    remaining_indices = epoch_order[
        first_image:last_image
    ]

    remaining_dataset = Subset(
        dataset,
        remaining_indices
    )


    loader = DataLoader(
        remaining_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )


    model.train()

    optimizer.zero_grad()


    # Process remaining training batches
    for batch_index, (images, targets) in enumerate(
        loader,
        start=start_batch
    ):

        images_in_batch = len(images)

        images = [
            image.to(device)
            for image in images
        ]

        targets = [
            {
                key: value.to(device)
                for key, value in target.items()
            }
            for target in targets
        ]


        # Forward pass
        loss_dict = model(
            list(images),
            list(targets)
        )

        loss = sum(loss_dict.values())

        loss_value = loss.item()

        epoch_losses.append(loss_value)


        # Gradient accumulation
        group_start = (
            batch_index // args.accumulation_steps
        ) * args.accumulation_steps

        group_size = min(
            args.accumulation_steps,
            total_batches - group_start
        )

        scaled_loss = loss / group_size

        scaled_loss.backward()


        # Update weights at accumulation boundaries
        update_due = (
            (batch_index + 1) % args.accumulation_steps == 0
            or batch_index + 1 == total_batches
        )

        if update_due:

            optimizer.step()

            optimizer.zero_grad()


        session_images += images_in_batch


        print(
            f"Epoch: {epoch + 1} | "
            f"Batch: {batch_index + 1}/{total_batches} | "
            f"Loss: {loss_value:.4f}"
        )


        # Release completed batch tensors
        del images
        del targets
        del loss_dict
        del loss
        del scaled_loss


        # Determine whether this training session is finished
        session_complete = (
            args.session_size is not None
            and session_images >= args.session_size
        )

        epoch_complete = (
            batch_index + 1 == total_batches
        )


        if session_complete and update_due and not epoch_complete:

            if device.type == "mps":

                torch.mps.synchronize()

            elapsed_epoch_time += (
                time.perf_counter() - epoch_start
            )


            save_checkpoint(
                completed_epochs=epoch,
                next_batch=batch_index + 1,
                saved_order=epoch_order,
                saved_losses=epoch_losses,
                saved_duration=elapsed_epoch_time
            )


            print("\nTraining session completed.")
            print("Current epoch:", epoch + 1)

            print(
                "Processed batches:",
                batch_index + 1
            )

            print(
                "Remaining batches:",
                total_batches - batch_index - 1
            )

            print("Checkpoint saved:", checkpoint_path)
            print("Resume training when ready.")

            raise SystemExit(0)


    # Save completed training work before evaluation
    if start_batch < total_batches:

        if device.type == "mps":

            torch.mps.synchronize()

        elapsed_epoch_time += (
            time.perf_counter() - epoch_start
        )


        save_checkpoint(
            completed_epochs=epoch,
            next_batch=total_batches,
            saved_order=epoch_order,
            saved_losses=epoch_losses,
            saved_duration=elapsed_epoch_time
        )


    # Keep training and evaluation in separate sessions
    if (
        args.session_size is not None
        and session_images > 0
    ):

        print(
            "\nAll training batches for this epoch completed."
        )

        print("Checkpoint saved:", checkpoint_path)
        print("Resume to perform epoch evaluation.")

        raise SystemExit(0)


    # Evaluation
    evaluation_start = time.perf_counter()

    average_loss = (
        sum(epoch_losses) / len(epoch_losses)
    )

    if device.type == "mps":

        torch.mps.empty_cache()


    # Resumable evaluation
    if args.session_size is not None:

        result = evaluate_session(
            model,
            {
                "train": dataset,
                "val": val_dataset
            },
            device,
            evaluation_cache / f"epoch_{epoch + 1}",
            args.session_size
        )


        # Evaluation session finished but more work remains
        if result is None:

            print("\nEvaluation session completed.")

            print(
                "Predictions saved. Resume when ready."
            )

            raise SystemExit(0)


        # All evaluation predictions have been collected
        metrics, evaluation_duration = result

        train_metrics = metrics["train"]
        val_metrics = metrics["val"]


    # Traditional uninterrupted evaluation
    else:

        train_metrics = evaluate_model(
            model,
            dataset,
            device
        )

        val_metrics = evaluate_model(
            model,
            val_dataset,
            device
        )

        evaluation_duration = (
            time.perf_counter() - evaluation_start
        )


    # Calculate active epoch duration
    epoch_duration = (
        elapsed_epoch_time + evaluation_duration
    )


    print("\nEpoch completed:", epoch + 1)
    print("Average epoch loss:", average_loss)

    print(
        "Epoch duration:",
        round(epoch_duration, 2),
        "seconds"
    )

    print("Training mAP:", train_metrics["map"])
    print("Validation mAP:", val_metrics["map"])


    # Prevent duplicate history entries
    recorded = False

    if history_path.exists():

        with history_path.open(newline="") as file:

            recorded = any(
                int(row["epoch"]) == epoch + 1
                for row in csv.DictReader(file)
            )


    # Save epoch metrics
    if not recorded:

        save_metrics({

            "epoch": epoch + 1,

            "training_images": len(dataset),
            "validation_images": len(val_dataset),

            "train_map": train_metrics["map"],
            "train_map_50": train_metrics["map_50"],
            "train_map_75": train_metrics["map_75"],

            "val_map": val_metrics["map"],
            "val_map_50": val_metrics["map_50"],
            "val_map_75": val_metrics["map_75"],

            "average_loss": average_loss,
            "epoch_duration": epoch_duration,

            "batch_size": args.batch_size,

            "accumulation_steps":
                args.accumulation_steps,

            "effective_batch_size":
                effective_batch_size,

            "learning_rate":
                optimizer.param_groups[0]["lr"]

        }, history_path)


    # Save best-performing model
    if val_metrics["map"] > best_val_map:

        best_val_map = val_metrics["map"]

        epochs_without_improvement = 0

        torch.save(
            model.state_dict(),
            best_model_path
        )

        print(
            "New best model saved:",
            best_val_map
        )


    else:

        epochs_without_improvement += 1

        print(
            "Epochs without improvement:",
            epochs_without_improvement
        )


    # Reset state for next epoch
    start_batch = 0

    epoch_order = None

    epoch_losses = []

    elapsed_epoch_time = 0.0

    model.train()


    # Save completed epoch
    save_checkpoint(
        completed_epochs=epoch + 1
    )

    torch.save(
        model.state_dict(),
        model_path
    )


    # Early stopping
    if epochs_without_improvement >= args.patience:

        print(
            "Early stopping triggered at epoch:",
            epoch + 1
        )

        break


    # Return control to the training manager
    if args.session_size is not None:

        break


print("Model saved successfully")
