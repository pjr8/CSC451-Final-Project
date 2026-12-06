"""Independently reconstruct 100 forecast windows from the archived NOAA PSV files."""

import argparse
import csv
import gzip
import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from pilot import GOOD_CODES, ROOT, SPLITS, STATION, read_data
from sequence_pilot import FORECAST_HOURS, HISTORY_HOURS, make_sequences


HOUR = timedelta(hours=1)
WINDOWS_PER_SPLIT = 50
SEED = 451


def hourly_reference(start, stop):
    """Select the last passing station report for each hour using only stdlib parsing."""
    readings = {}
    manifest = json.loads((ROOT / "data/raw/manifest.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        with gzip.open(ROOT / "data/raw" / item["file"], "rt", encoding="utf-8", newline="") as psv:
            for row in csv.DictReader(psv, delimiter="|"):
                if row["STATION"] != STATION:
                    continue
                if row["temperature_Quality_Code"] not in GOOD_CODES.get(row["temperature_Source_Code"], set()):
                    continue
                try:
                    observed = datetime.fromisoformat(row["DATE"].replace("Z", "+00:00"))
                    observed = observed.replace(tzinfo=timezone.utc) if observed.tzinfo is None else observed.astimezone(timezone.utc)
                    temperature = float(row["temperature"])
                except ValueError:
                    continue
                if not (start <= observed < stop) or not math.isfinite(temperature):
                    continue
                endpoint = observed.replace(minute=0, second=0, microsecond=0)
                endpoint += HOUR if endpoint != observed else timedelta(0)
                if start < endpoint < stop and (endpoint not in readings or observed >= readings[endpoint][0]):
                    readings[endpoint] = observed, temperature
    return readings


def audit_labels(output_dir):
    frame, _ = read_data()
    sample = random.Random(SEED)
    rows = []
    for split in ("train", "validation"):
        dates = SPLITS[split]
        start, stop = (datetime.fromisoformat(date).replace(tzinfo=timezone.utc) for date in dates)
        reference = hourly_reference(start, stop)
        inputs, targets, origins = make_sequences(frame, *dates)
        for index in sorted(sample.sample(range(len(origins)), WINDOWS_PER_SPLIT)):
            origin = origins[index].to_pydatetime()
            history = [reference[origin - ((HISTORY_HOURS - 1 - h) * HOUR)] for h in range(HISTORY_HOURS)]
            future = [reference[origin + ((h + 1) * HOUR)] for h in range(FORECAST_HOURS)]
            np.testing.assert_array_equal(inputs[index, :, 0], np.array([r[1] for r in history], dtype=np.float32))
            np.testing.assert_array_equal(targets[index], np.array([r[1] for r in future], dtype=np.float32))
            assert history[-1][0] <= origin < future[0][0]
            assert start <= history[0][0] and future[-1][0] < stop
            rows.append({"split": split, "origin_utc": origin.isoformat(),
                         "first_target_source_time_utc": future[0][0].isoformat(),
                         "first_target_celsius": future[0][1], "input_hours_agreed": len(history),
                         "target_hours_agreed": len(future)})

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "label_audit.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"method": "Independent reconstruction from NOAA raw PSV with Python csv and datetime.",
               "sample_seed": SEED, "train_windows": WINDOWS_PER_SPLIT, "validation_windows": WINDOWS_PER_SPLIT,
               "windows_checked": len(rows), "windows_agreed": len(rows),
               "input_values_agreed": len(rows) * HISTORY_HOURS, "target_values_agreed": len(rows) * FORECAST_HOURS,
               "units": "Degrees Celsius as specified by NOAA GHCNh.", "test_windows_checked": 0,
               "manual_team_labels": False, "two_person_labeling_performed": False}
    (output_dir / "label_audit.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "final")
    audit_labels(parser.parse_args().output_dir)
