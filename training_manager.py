
import sys
import json
import time
import subprocess
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
EXPERIMENTS_DIR = PROJECT_DIR / "experiments"

EXPERIMENTS_DIR.mkdir(exist_ok=True)


# Read checkpoint information
def get_training_status(checkpoint_path):

    code = """
import sys
import json
import torch

checkpoint = torch.load(
    sys.argv[1],
    map_location="cpu",
    weights_only=True
)

status = {
    key: checkpoint.get(key)
    for key in (
        "training_images",
        "validation_images",
        "batch_size",
        "accumulation_steps",
        "total_batches"
    )
}

status.update(
    epoch=checkpoint["epoch"],
    next_batch=checkpoint.get("next_batch", 0),
    best_val_map=checkpoint.get("best_val_map", -1),
    epochs_without_improvement=checkpoint.get(
        "epochs_without_improvement", 0
    ),
    learning_rate=checkpoint[
        "optimizer_state_dict"
    ]["param_groups"][0]["lr"]
)

print(json.dumps(status))
"""

    result = subprocess.check_output(
        [
            sys.executable,
            "-c",
            code,
            str(checkpoint_path)
        ],
        text=True
    )

    return json.loads(result)


# Validate numerical input
def positive_integer(prompt, default=None, maximum=None):

    while True:

        suffix = (
            f" [{default}]"
            if default is not None
            else ""
        )

        value = input(
            f"{prompt}{suffix}: "
        ).strip()

        try:

            number = int(value) if value else default

            if (
                number is not None
                and number > 0
                and (
                    maximum is None
                    or number <= maximum
                )
            ):

                return number

        except ValueError:

            pass

        if maximum is not None:

            print(
                f"Enter an integer between 1 and {maximum}."
            )

        else:

            print("Enter a valid positive integer.")


# Select or create an experiment
def select_experiment():

    experiments = sorted(
        directory.name
        for directory in EXPERIMENTS_DIR.iterdir()
        if directory.is_dir()
        and (
            (directory / "checkpoint.pth").exists()
            or
            (directory / "training_config.json").exists()
        )
    )

    while True:

        print("\n" + "=" * 55)
        print("       HYPERSPECTRAL TRAINING MANAGER")
        print("=" * 55)

        print("\nAvailable experiments:\n")

        for index, experiment in enumerate(
            experiments,
            start=1
        ):

            print(f"{index}. {experiment}")

        new_option = len(experiments) + 1

        print(f"{new_option}. Create new experiment")
        print("0. Exit")

        choice = input(
            "\nSelect experiment: "
        ).strip()

        if choice == "0":

            return None

        if not choice.isdigit():

            print("Invalid selection.")
            continue

        index = int(choice)

        if 1 <= index <= len(experiments):

            return experiments[index - 1]

        if index == new_option:

            name = input(
                "New experiment name: "
            ).strip()

            if (
                name
                and name not in (".", "..")
                and "/" not in name
                and "\\" not in name
                and not (EXPERIMENTS_DIR / name).exists()
            ):

                return name

        print(
            "Invalid selection or experiment already exists."
        )


# Load experiment configuration
def get_configuration(experiment):

    directory = EXPERIMENTS_DIR / experiment

    checkpoint_path = directory / "checkpoint.pth"
    config_path = directory / "training_config.json"

    saved = {}

    if config_path.exists():

        saved = json.loads(
            config_path.read_text()
        )

    status = {}

    if checkpoint_path.exists():

        status = get_training_status(checkpoint_path)

        # Older experiments used 20 validation images
        if status.get("validation_images") is None:

            status["validation_images"] = 20

    config = {
        "experiment": experiment
    }

    print("\nTRAINING CONFIGURATION")
    print("-" * 55)

    settings = (
        ("training_images", "Training images", 2398, 2398),
        ("validation_images", "Validation images", 300, 300),
        ("batch_size", "Batch size", 1, None),
        ("accumulation_steps", "Accumulation steps", 2, None)
    )

    for key, label, default, maximum in settings:

        value = status.get(key)

        if value is None:

            value = positive_integer(
                label,
                saved.get(key, default),
                maximum
            )

        else:

            print(f"{label}: {value}")

        config[key] = value

    effective_batch_size = (
        config["batch_size"]
        * config["accumulation_steps"]
    )

    while True:

        session_size = positive_integer(
            "Images per session",
            saved.get("session_size", 50)
        )

        if session_size % effective_batch_size == 0:

            break

        print(
            "Session size must be divisible by "
            f"{effective_batch_size}."
        )

    config["session_size"] = session_size

    config["patience"] = positive_integer(
        "Early stopping patience",
        saved.get(
            "patience",
            2 if checkpoint_path.exists() else 5
        )
    )

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    config_path.write_text(
        json.dumps(config, indent=4)
    )

    return config


# Determine evaluation progress from saved chunk files
def evaluation_count(directory, split):

    cursor = 0

    for path in sorted(
        (directory / split).glob("chunk_*.pth")
    ):

        _, start, end = path.stem.split("_")

        start = int(start)
        end = int(end)

        if start != cursor or end <= cursor:

            raise RuntimeError(
                f"Invalid evaluation chunk: {path}"
            )

        cursor = end

    return cursor


# Generate progress bars
def progress_bar(processed, total):

    progress = processed / total

    filled = int(progress * 30)

    bar = (
        "#" * filled
        + "-" * (30 - filled)
    )

    return f"[{bar}] {progress:.1%}"


# Display training and evaluation status
def display_status(config, status):

    training_images = config["training_images"]
    validation_images = config["validation_images"]

    batch_size = config["batch_size"]
    session_size = config["session_size"]
    accumulation_steps = config["accumulation_steps"]

    processed = min(
        status["next_batch"] * batch_size,
        training_images
    )

    remaining = training_images - processed

    total_batches = (
        status.get("total_batches")
        or
        (
            training_images + batch_size - 1
        ) // batch_size
    )

    print("\n" + "=" * 55)
    print("       HYPERSPECTRAL TRAINING MANAGER")
    print("=" * 55)

    print(f"Experiment:             {config['experiment']}")
    print(f"Completed epochs:       {status['epoch']}")
    print(f"Current epoch:          {status['epoch'] + 1}")
    print(f"Training images:        {training_images}")
    print(f"Validation images:      {validation_images}")
    print(f"Images per session:     {session_size}")
    print(f"Batch size:             {batch_size}")
    print(f"Accumulation steps:     {accumulation_steps}")

    print(
        f"Effective batch size:   "
        f"{batch_size * accumulation_steps}"
    )

    print(
        f"Learning rate:          "
        f"{status.get('learning_rate', 0.005)}"
    )

    best = status["best_val_map"]

    if best >= 0:

        print(
            f"Best validation mAP:    {best:.2%}"
        )

    else:

        print("Best validation mAP:    Not evaluated yet")

    print(
        f"Epochs without improvement: "
        f"{status['epochs_without_improvement']}/"
        f"{config['patience']}"
    )

    print("-" * 55)
    print("TRAINING PROGRESS")
    print("-" * 55)

    print(f"Images processed:       {processed}")
    print(f"Images remaining:       {remaining}")

    print(
        "Progress:",
        progress_bar(
            processed,
            training_images
        )
    )

    # Training is still in progress
    if status["next_batch"] < total_batches:

        print("\nCurrent phase: TRAINING")

        print(
            f"Next session: Image positions "
            f"{processed + 1}-"
            f"{min(processed + session_size, training_images)}"
        )

    # Training finished; evaluation is pending
    else:

        evaluation_directory = (
            EXPERIMENTS_DIR
            / config["experiment"]
            / "evaluation_cache"
            / f"epoch_{status['epoch'] + 1}"
        )

        train_evaluated = evaluation_count(
            evaluation_directory,
            "train"
        )

        val_evaluated = evaluation_count(
            evaluation_directory,
            "val"
        )

        if (
            train_evaluated > training_images
            or val_evaluated > validation_images
        ):

            raise RuntimeError(
                "Evaluation cache exceeds dataset size."
            )

        print("\nCurrent phase: EVALUATION")

        print("-" * 55)
        print("EVALUATION PROGRESS")
        print("-" * 55)

        print(
            f"Training evaluation: "
            f"{train_evaluated}/{training_images}"
        )

        print(
            progress_bar(
                train_evaluated,
                training_images
            )
        )

        print(
            f"\nValidation evaluation: "
            f"{val_evaluated}/{validation_images}"
        )

        print(
            progress_bar(
                val_evaluated,
                validation_images
            )
        )

        total_evaluated = (
            train_evaluated + val_evaluated
        )

        total_images = (
            training_images + validation_images
        )

        print(
            f"\nTotal evaluated: "
            f"{total_evaluated}/{total_images}"
        )

        print(
            f"Images remaining: "
            f"{total_images - total_evaluated}"
        )

        print(
            progress_bar(
                total_evaluated,
                total_images
            )
        )

        if train_evaluated < training_images:

            print(
                f"\nNext session: Evaluate training images "
                f"{train_evaluated + 1}-"
                f"{min(train_evaluated + session_size, training_images)}"
            )

        elif val_evaluated < validation_images:

            print(
                f"\nNext session: Evaluate validation images "
                f"{val_evaluated + 1}-"
                f"{min(val_evaluated + session_size, validation_images)}"
            )

        else:

            print(
                "\nNext session: Calculate global mAP "
                "and finalize epoch"
            )

    print("=" * 55)


# Execute one training or evaluation session
def run_training(config, resume):

    command = [
        sys.executable,
        str(PROJECT_DIR / "train.py"),

        "--experiment",
        config["experiment"],

        "--subset-size",
        str(config["training_images"]),

        "--validation-size",
        str(config["validation_images"]),

        "--additional-epochs",
        "1",

        "--batch-size",
        str(config["batch_size"]),

        "--accumulation-steps",
        str(config["accumulation_steps"]),

        "--session-size",
        str(config["session_size"]),

        "--patience",
        str(config["patience"])
    ]

    if resume:

        command.append("--resume")

    start_time = time.perf_counter()

    result = subprocess.run(
        command,
        cwd=PROJECT_DIR
    )

    duration = time.perf_counter() - start_time

    print(
        f"\nSession duration: {duration:.2f} seconds"
    )

    return result.returncode


# Main application
def main():

    experiment = select_experiment()

    if experiment is None:

        return

    config = get_configuration(experiment)

    checkpoint_path = (
        EXPERIMENTS_DIR
        / experiment
        / "checkpoint.pth"
    )

    while True:

        resume = checkpoint_path.exists()

        if resume:

            status = get_training_status(
                checkpoint_path
            )

        else:

            status = {
                "epoch": 0,
                "next_batch": 0,
                "best_val_map": -1,
                "epochs_without_improvement": 0,
                "learning_rate": 0.005
            }

        display_status(
            config,
            status
        )

        if (
            status["epochs_without_improvement"]
            >= config["patience"]
        ):

            print("Early stopping reached.")

            return

        if "--auto" in sys.argv:

            cooldown_seconds = 60

            for remaining in range(cooldown_seconds, 0, -1):
                print(
                    f"\rCooldown: {remaining:3d} seconds remaining",
                    end="",
                    flush=True
                )
                time.sleep(1)

            print("\nContinuing automatically...")
            choice = "y"

        else:

            choice = input(
                "\nContinue? [y/n]: "
            ).strip().lower()

        if choice == "n":

            print(
                "Stopped. Saved progress retained."
            )

            return

        if choice != "y":

            print("Please enter y or n.")

            continue

        return_code = run_training(
            config,
            resume
        )

        if return_code != 0:

            print(
                "Session failed. "
                "Last successful checkpoint retained."
            )

            return

        print("\nSession completed successfully.")
        print("Allow your Mac to cool down before continuing.")


if __name__ == "__main__":

    try:

        main()

    except (KeyboardInterrupt, EOFError):

        print(
            "\nStopped. Saved progress retained."
        )

    except (
        subprocess.CalledProcessError,
        OSError,
        ValueError,
        RuntimeError
    ) as error:

        print(f"Unable to continue: {error}")

        sys.exit(1)
