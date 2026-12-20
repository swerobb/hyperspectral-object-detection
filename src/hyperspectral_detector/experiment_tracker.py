import csv
from pathlib import Path





def save_metrics(metrics, history_path):
    rows = []

    if history_path.exists():
        with history_path.open("r", newline="") as file:
            rows = list(csv.DictReader(file))

    rows.append(metrics)

    fieldnames = list(dict.fromkeys(
        key for row in rows for key in row
    ))

    with history_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(rows)