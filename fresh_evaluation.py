"""Freeze the final model, then collect and score a new NOAA archive sample."""

import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch

from pilot import ROOT, SPLITS, STATION, clean_observations
from progress_benchmark import error_metrics
from sequence_pilot import FORECAST_HOURS, HISTORY_HOURS, TemperatureGRU, make_sequences

FINAL = ROOT / "results" / "final"
OUTPUT = FINAL / "fresh"
PROTOCOL = ROOT / "data" / "FRESH_PROTOCOL.md"
AMENDMENT = ROOT / "data" / "FRESH_PROTOCOL_AMENDMENT.md"
SOURCE_URL = (
    "https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/access/"
    f"by-year/2026/psv/GHCNh_{STATION}_2026.psv"
)
SOURCE_COLUMNS = ["STATION", "DATE", "temperature", "temperature_Quality_Code", "temperature_Source_Code"]
LCD_URL = f"https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/2026/LCD_{STATION}_2026.csv"
LCD_COLUMNS = ["STATION", "DATE", "REPORT_TYPE", "SOURCE", "HourlyDryBulbTemperature", "REM"]
ARCHIVE_START = pd.Timestamp("2026-06-01", tz="UTC")
ARCHIVE_STOP = pd.Timestamp("2026-12-02", tz="UTC")
ORIGIN_START = pd.Timestamp("2026-07-01", tz="UTC")
ORIGIN_STOP = pd.Timestamp("2026-12-01", tz="UTC")
CASES = 30


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def freeze(checkpoint, selection, output):
    manifest = read_json(selection)
    representative = next(row for row in manifest["seed_checkpoints"] if row["seed"] == 11)
    checksum = sha256(checkpoint)
    if manifest["representative_seed"] != 11 or representative["sha256"] != checksum:
        raise ValueError("Checkpoint differs from the representative model in the frozen selection.")
    output.mkdir(parents=True, exist_ok=True)
    receipt = {"frozen_at_utc": utc_now(), "training_frozen_at_utc": manifest["frozen_at_utc"],
               "selected_run_id": manifest["selected_run_id"], "checkpoint_sha256": checksum,
               "selection_sha256": sha256(selection), "protocol_sha256": sha256(PROTOCOL)}
    # Keep the first receipt so a replay cannot move the freeze date.
    with (output / "freeze.json").open("x", encoding="utf-8") as receipt_file:
        json.dump(receipt, receipt_file, indent=2)
        receipt_file.write("\n")
    return receipt


def verify_freeze(checkpoint, selection, output):
    receipt = read_json(output / "freeze.json")
    for key, path in (("checkpoint_sha256", checkpoint), ("selection_sha256", selection),
                      ("protocol_sha256", PROTOCOL)):
        if receipt[key] != sha256(path):
            raise ValueError(f"{path} has changed since the model was frozen.")
    return receipt


def collect(output):
    source_file = output / "source.json"
    excerpt_file = output / "noaa_2026_excerpt.psv.gz"
    if source_file.exists():
        source = read_json(source_file)
        if sha256(excerpt_file) != source["excerpt_gzip_sha256"]:
            raise ValueError("Fresh data excerpt checksum mismatch.")
        return pd.read_csv(excerpt_file, sep="|", dtype=str, keep_default_na=False), source

    started_at = utc_now()
    with urlopen(SOURCE_URL, timeout=90) as response:
        raw = response.read()
        etag = response.headers.get("ETag")
        modified = response.headers.get("Last-Modified")
    collected_at = utc_now()
    full = pd.read_csv(BytesIO(raw), sep="|", usecols=SOURCE_COLUMNS, dtype=str, keep_default_na=False)
    times = pd.to_datetime(full["DATE"], utc=True, errors="coerce")
    in_span = times.ge(ARCHIVE_START) & times.lt(ARCHIVE_STOP)
    subset = full.loc[in_span, SOURCE_COLUMNS].copy()
    # Save only the temperature fields needed to replay the registered calendar selection.
    excerpt = subset.to_csv(sep="|", index=False, lineterminator="\n").encode("utf-8")
    compressed = gzip.compress(excerpt, mtime=0)
    source = {"source_url": SOURCE_URL, "license": "CC0-1.0", "station_id": STATION,
              "collection_started_utc": started_at, "collected_at_utc": collected_at,
              "source_etag": etag, "source_last_modified": modified,
              "full_source_sha256": hashlib.sha256(raw).hexdigest(),
              "full_source_bytes": len(raw), "full_source_rows": len(full),
              "excerpt_rows": len(subset), "excerpt_gzip_sha256": hashlib.sha256(compressed).hexdigest(),
              "archive_start_utc_inclusive": ARCHIVE_START.isoformat(),
              "archive_stop_utc_exclusive": ARCHIVE_STOP.isoformat()}
    excerpt_file.write_bytes(compressed)
    write_json(source_file, source)
    return subset, source


def lcd_utc(frame):
    return pd.to_datetime(frame["DATE"], utc=True, errors="coerce") + pd.Timedelta(hours=5)


def collect_lcd(output):
    source_file = output / "lcdv2_source.json"
    excerpt_file = output / "lcdv2_2026_excerpt.csv.gz"
    if source_file.exists():
        source = read_json(source_file)
        if sha256(excerpt_file) != source["excerpt_gzip_sha256"] or sha256(AMENDMENT) != source["amendment_sha256"]:
            raise ValueError("Fresh LCDv2 excerpt or amendment checksum mismatch.")
        return pd.read_csv(excerpt_file, dtype=str, keep_default_na=False), source

    started_at = utc_now()
    with urlopen(LCD_URL, timeout=90) as response:
        raw = response.read()
        etag = response.headers.get("ETag")
        modified = response.headers.get("Last-Modified")
    collected_at = utc_now()
    full = pd.read_csv(BytesIO(raw), usecols=LCD_COLUMNS, dtype=str, keep_default_na=False)
    times = lcd_utc(full)
    subset = full.loc[times.ge(ARCHIVE_START) & times.lt(ARCHIVE_STOP), LCD_COLUMNS].copy()
    excerpt = subset.to_csv(index=False, lineterminator="\n").encode("utf-8")
    compressed = gzip.compress(excerpt, mtime=0)
    source = {"source_url": LCD_URL, "product": "NOAA NCEI LCDv2", "license": "CC0-1.0", "station_id": STATION,
              "collection_started_utc": started_at, "collected_at_utc": collected_at,
              "source_etag": etag, "source_last_modified": modified,
              "full_source_sha256": hashlib.sha256(raw).hexdigest(),
              "full_source_bytes": len(raw), "full_source_rows": len(full),
              "excerpt_rows": len(subset), "excerpt_gzip_sha256": hashlib.sha256(compressed).hexdigest(),
              "amendment_sha256": sha256(AMENDMENT),
              "archive_start_utc_inclusive": ARCHIVE_START.isoformat(),
              "archive_stop_utc_exclusive": ARCHIVE_STOP.isoformat(),
              "documentation": ["https://www.ncei.noaa.gov/oa/local-climatological-data/v2/doc/lcdv2_DOCUMENTATION.pdf",
                                "https://aviationweather.gov/help/data/"]}
    excerpt_file.write_bytes(compressed)
    write_json(source_file, source)
    return subset, source


def clean_lcd(frame):
    """Check LCDv2 values and converted dates against the original METAR remarks."""
    frame = frame.assign(utc=lcd_utc(frame),
                         temperature=pd.to_numeric(frame["HourlyDryBulbTemperature"], errors="coerce"))
    valid = frame["STATION"].eq(STATION) & frame["utc"].notna() & np.isfinite(frame["temperature"])
    numeric = frame.loc[valid]
    metar = numeric.loc[numeric["REPORT_TYPE"].isin(["FM-15", "FM-16"])]
    reports = metar["REM"]
    metar_time = reports.str.extract(r"\bKBDL\s+(\d{6})Z\b", expand=False)
    time_match = metar_time.eq(metar["utc"].dt.strftime("%d%H%M")).fillna(False)
    tenths = reports.str.extract(r"\bT([01])(\d{3})(?=[01]\d{3}|////)")
    decoded_tenths = (1 - 2 * pd.to_numeric(tenths[0])) * pd.to_numeric(tenths[1]) / 10
    whole = (reports.str.split(" RMK ", n=1).str[0]
             .str.extract(r"\b(M?\d{2})/(?:M?\d{2}|//)(?!\S)", expand=False))
    decoded = decoded_tenths.fillna(pd.to_numeric(whole.str.replace("M", "-")))
    temperature_match = np.isclose(decoded, metar["temperature"], atol=0.05, rtol=0)
    accepted = metar.loc[time_match & temperature_match].copy()
    accepted["DATE"] = accepted["utc"]
    duplicates = accepted.duplicated(["STATION", "DATE"]).sum()
    cleaned = accepted.drop_duplicates(["STATION", "DATE"], keep="last")
    counts = {"raw_records": len(frame), "missing_or_invalid_station_timestamp_or_temperature": int((~valid).sum()),
              "excluded_non_metar_reports": len(numeric) - len(metar),
              "excluded_timestamp_mismatches": int((~time_match).sum()),
              "excluded_temperature_mismatches_after_time_check": int((time_match & ~temperature_match).sum()),
              "duplicate_station_timestamps": int(duplicates), "retained_observations": len(cleaned)}
    return cleaned, counts


def calendar_sequences(frame):
    inputs, targets, origins = make_sequences(frame, ARCHIVE_START.date(), ARCHIVE_STOP.date())
    candidate = (origins >= ORIGIN_START) & (origins < ORIGIN_STOP) & (origins.hour == 0)
    return inputs, targets, origins, np.flatnonzero(candidate)


@torch.inference_mode()
def forecast(checkpoint_path, inputs):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint["history_hours"], checkpoint["forecast_hours"]) != (HISTORY_HOURS, FORECAST_HOURS):
        raise ValueError("Checkpoint horizon differs from the fresh evaluation protocol.")
    if checkpoint["training_fraction"] != 1.0 or checkpoint.get("seed", 11) != 11:
        raise ValueError("Use the frozen seed 11 final model trained on all training windows.")
    model = TemperatureGRU(checkpoint["hidden_size"], checkpoint["layers"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    mean, scale = checkpoint["mean"], checkpoint["scale"]
    predicted = model(torch.from_numpy((inputs - mean) / scale)).numpy() * scale + mean
    if not np.isfinite(predicted).all():
        raise ValueError("GRU produced a non-finite prediction.")
    return predicted, checkpoint["epoch"]


def score(checkpoint, selection, output):
    receipt = verify_freeze(checkpoint, selection, output)
    observed, source = collect(output)
    if datetime.fromisoformat(source["collection_started_utc"]) < datetime.fromisoformat(receipt["frozen_at_utc"]):
        raise ValueError("The archive was retrieved before model freeze.")
    if datetime.fromisoformat(receipt["frozen_at_utc"]) < datetime.fromisoformat(receipt["training_frozen_at_utc"]):
        raise ValueError("The fresh-data receipt predates the training freeze.")

    frame, cleaning = clean_observations(observed)
    inputs, targets, origins, eligible = calendar_sequences(frame)
    if len(eligible) < CASES:
        write_json(output / "initial_ghcnh_check.json",
                   {"source": source, "cleaning": cleaning, "complete_daily_cases": len(eligible),
                    "numeric_code_counts": [
                        {"source_code": code, "quality_code": flag, "count": int(count)}
                        for (code, flag), count in observed.loc[
                            pd.to_numeric(observed["temperature"], errors="coerce").notna()
                        ].groupby(["temperature_Source_Code", "temperature_Quality_Code"]).size().items()
                    ], "predictions_scored": 0})
        observed, source = collect_lcd(output)
        if datetime.fromisoformat(source["collection_started_utc"]) < datetime.fromisoformat(receipt["frozen_at_utc"]):
            raise ValueError("The LCDv2 archive was retrieved before model freeze.")
        frame, cleaning = clean_lcd(observed)
        inputs, targets, origins, eligible = calendar_sequences(frame)
    selected = eligible[:CASES]
    if len(selected) != CASES:
        raise ValueError(f"Found {len(selected)} complete daily cases, expected {CASES}.")
    inputs, targets, origins = inputs[selected], targets[selected], origins[selected]
    first_source_hour = origins[0] - pd.Timedelta(hours=HISTORY_HOURS - 1)
    if first_source_hour <= pd.Timestamp(SPLITS["test"][1], tz="UTC"):
        raise ValueError("Fresh input timestamps overlap with the original dataset partitions.")
    predicted, epoch = forecast(checkpoint, inputs)
    persistence = np.repeat(inputs[:, -1, :], FORECAST_HOURS, axis=1)
    prior_day = inputs[:, -FORECAST_HOURS:, 0]
    predictions = {"gru": predicted, "persistence": persistence, "repeat_prior_day": prior_day}
    scores = {}
    for name, values in predictions.items():
        mae, rmse = error_metrics(values, targets)
        scores[name] = {"mae_celsius": mae, "rmse_celsius": rmse}

    cases = []
    for index, origin in enumerate(origins):
        mae, rmse = error_metrics(predicted[index], targets[index])
        cases.append({"origin_utc": origin, "input_start_utc": origin - pd.Timedelta(hours=HISTORY_HOURS - 1),
                      "first_target_utc": origin + pd.Timedelta(hours=1),
                      "last_target_utc": origin + pd.Timedelta(hours=FORECAST_HOURS),
                      "gru_mae_celsius": mae, "gru_rmse_celsius": rmse})
    cases_df = pd.DataFrame(cases)
    assert cases_df["first_target_utc"].iloc[1:].gt(cases_df["last_target_utc"].shift().iloc[1:]).all()
    cases_df.to_csv(output / "cases.csv", date_format="%Y-%m-%dT%H:%M:%SZ", index=False)
    predictions_df = pd.DataFrame({"origin_utc": origins.repeat(FORECAST_HOURS),
                                   "lead_hour": np.tile(np.arange(1, FORECAST_HOURS + 1), CASES),
                                   "observed_celsius": targets.ravel(),
                                   **{f"{name}_celsius": values.ravel() for name, values in predictions.items()}})
    predictions_df.to_csv(output / "predictions.csv", date_format="%Y-%m-%dT%H:%M:%SZ", index=False)
    report = {"kind": "Post-training collection of unseen historical weather observations",
              "prospective_live_test": False, "frozen_checkpoint_epoch": epoch, "seed": 11,
              "forecast_cases": CASES, "hourly_target_count": CASES * FORECAST_HOURS,
              "all_complete_daily_origins_in_calendar": len(eligible),
              "calendar_daily_origins": (ORIGIN_STOP - ORIGIN_START).days,
              "first_origin_utc": origins[0].isoformat(), "last_origin_utc": origins[-1].isoformat(),
              "last_target_utc": cases_df["last_target_utc"].iloc[-1].isoformat(),
              "target_intervals_overlap": False, "input_histories_can_overlap": True,
              "observed_target_mean_celsius": float(np.mean(targets)),
              "median_observed_daily_swing_celsius": float(np.median(np.ptp(targets, axis=1))),
              "cleaning_counts_for_archive_excerpt": cleaning, "source": source, "freeze": receipt,
              "metrics": scores}
    write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("--checkpoint", type=Path, default=FINAL / "sequence_checkpoint.pt")
    parser.add_argument("--selection", type=Path, default=FINAL / "selection.json")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run = freeze if args.action == "freeze" else score
    print(json.dumps(run(args.checkpoint, args.selection, args.output_dir), indent=2))
