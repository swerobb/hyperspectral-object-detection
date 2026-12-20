import time
from pathlib import Path

import torch
from torchmetrics.detection.mean_ap import MeanAveragePrecision


def _predict(model, dataset, device, start, end):

    model.eval()

    with torch.no_grad():

        for index in range(start, end):

            image, target = dataset[index]

            prediction = model([image.to(device)])[0]

            yield (
                {
                    key: prediction[key].cpu()
                    for key in ("boxes", "scores", "labels")
                },
                {
                    key: value.cpu()
                    for key, value in target.items()
                }
            )


def _metric():

    return MeanAveragePrecision(
        box_format="xyxy",
        iou_type="bbox"
    )


def _results(metric):

    results = metric.compute()

    return {
        key: results[key].item()
        for key in ("map", "map_50", "map_75")
    }


def evaluate_model(model, dataset, device):

    metric = _metric()

    for prediction, target in _predict(
        model, dataset, device, 0, len(dataset)
    ):

        metric.update([prediction], [target])

    return _results(metric)


def _chunks(directory, dataset_size):

    cursor = 0
    files = []

    for path in sorted(directory.glob("chunk_*.pth")):

        _, first, last = path.stem.split("_")

        first = int(first)
        last = int(last)

        if first != cursor or not first < last <= dataset_size:
            raise RuntimeError(
                f"Invalid evaluation chunk: {path}"
            )

        cursor = last
        files.append(path)

    return cursor, files


def evaluate_session(
    model,
    datasets,
    device,
    directory,
    session_size
):

    directory = Path(directory)

    for split, dataset in datasets.items():

        split_dir = directory / split

        split_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        start, _ = _chunks(
            split_dir,
            len(dataset)
        )

        if start == len(dataset):
            continue

        end = min(
            start + session_size,
            len(dataset)
        )

        started = time.perf_counter()

        records = []

        for index, record in enumerate(
            _predict(
                model,
                dataset,
                device,
                start,
                end
            ),
            start=start
        ):

            records.append(record)

            print(
                f"Evaluating {split}: "
                f"{index + 1}/{len(dataset)}"
            )

        path = (
            split_dir
            / f"chunk_{start:08d}_{end:08d}.pth"
        )

        temporary = path.with_suffix(".tmp")

        torch.save({
            "records": records,
            "duration": time.perf_counter() - started
        }, temporary)

        temporary.replace(path)

        print(
            f"Saved {split} evaluation: "
            f"{end}/{len(dataset)}"
        )

        return None

    # All predictions have been collected.
    # Calculate global mAP separately for each dataset.

    started = time.perf_counter()
    duration = 0.0
    results = {}

    for split, dataset in datasets.items():

        _, files = _chunks(
            directory / split,
            len(dataset)
        )

        metric = _metric()

        for path in files:

            chunk = torch.load(
                path,
                map_location="cpu",
                weights_only=True
            )

            duration += chunk["duration"]

            for prediction, target in chunk["records"]:

                metric.update(
                    [prediction],
                    [target]
                )

            del chunk

        results[split] = _results(metric)

        del metric

    return (
        results,
        duration + time.perf_counter() - started
    )