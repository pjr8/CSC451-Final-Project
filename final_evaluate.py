"""Fit fixed baselines and score the frozen final models on the held-out split once."""

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pilot import SPLITS, read_data
from progress_benchmark import error_metrics, utc_text
from sequence_pilot import FORECAST_HOURS, HISTORY_HOURS, TemperatureGRU, make_sequences, train_epoch


SEEDS = (11, 22, 33)
REPRESENTATIVE_SEED = SEEDS[0]
INTERVAL_LEVEL = 0.9
BASELINE_CHECKPOINT = "baseline_models.pt"
BASELINE_REPORT = "baseline_training.json"
TEST_RECEIPT = "test_evaluation.json"


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(HISTORY_HOURS, 64), nn.ReLU(),
                         nn.Linear(64, FORECAST_HOURS))


def fit_ridge(train_x, train_y):
    """Fit an intercept and fixed-alpha ridge weights using training windows only."""
    x = train_x.squeeze(-1).astype(np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    x = (x - mean) / scale
    target_mean = train_y.mean(axis=0, dtype=np.float64)
    gram = x.T @ x + np.eye(x.shape[1])
    weights = np.linalg.solve(gram, x.T @ (train_y - target_mean))
    return {key: torch.from_numpy(value) for key, value in
            {"mean": mean, "scale": scale, "target_mean": target_mean, "weights": weights}.items()}


@torch.inference_mode()
def predict(model, windows, mean, scale, device):
    model.eval()
    x = torch.from_numpy((windows - mean) / scale)
    batches = x.split(32)
    predictions = [model(batch.to(device)).cpu().numpy() * scale + mean for batch in batches]
    forecast = np.concatenate(predictions)
    if forecast.shape != (len(windows), FORECAST_HOURS) or not np.isfinite(forecast).all():
        raise ValueError("The forecast has invalid values or dimensions.")
    return forecast


def fit_baseline(output):
    """Fit a small MLP and ridge once, without constructing the test split."""
    if (output / TEST_RECEIPT).exists():
        raise SystemExit("Baselines are frozen because test scoring has already opened.")
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    torch.set_num_threads(2)
    torch.manual_seed(REPRESENTATIVE_SEED)
    frame, _ = read_data()
    x, y, _ = make_sequences(frame, *SPLITS["train"])
    val_x, val_y, _ = make_sequences(frame, *SPLITS["validation"])
    mean, scale = float(x.mean()), float(x.std()) or 1.0
    inputs = torch.from_numpy((x - mean) / scale)
    targets = torch.from_numpy((y - mean) / scale)
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=128, shuffle=True,
                        generator=torch.Generator().manual_seed(REPRESENTATIVE_SEED))
    model = make_mlp()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best_mae = float("inf")
    best_epoch, best_state, history = 0, None, []
    start = time.perf_counter()

    for epoch in range(1, 13):
        train_mse = train_epoch(model, loader, optimizer, device) * scale ** 2
        forecast = predict(model, val_x, mean, scale, device)
        mae, rmse = error_metrics(forecast, val_y)
        history.append({"epoch": epoch, "train_mse_celsius2": train_mse,
                        "validation_mse_celsius2": rmse ** 2, "validation_mae_celsius": mae})
        if mae < best_mae:
            best_mae, best_epoch = mae, epoch
            best_state = {key: param.detach().clone() for key, param in model.state_dict().items()}
        if epoch - best_epoch >= 4:
            break

    checkpoint_path = output / BASELINE_CHECKPOINT
    torch.save({"mlp_state": best_state, "mlp_mean": mean, "mlp_scale": scale,
                "ridge": fit_ridge(x, y)}, checkpoint_path)
    report = {"hardware": "CPU", "training_windows": len(x), "validation_windows": len(val_x),
              "ridge_alpha": 1.0, "mlp_architecture": [HISTORY_HOURS, 64, FORECAST_HOURS],
              "mlp_parameters": sum(parameter.numel() for parameter in model.parameters()),
              "mlp_batch_size": 128, "mlp_optimizer": "Adam", "mlp_learning_rate": 0.001,
              "mlp_seed": REPRESENTATIVE_SEED, "mlp_max_epochs": 12, "mlp_patience": 4,
              "mlp_best_epoch": best_epoch, "mlp_best_validation_mae_celsius": best_mae,
              "fit_seconds": time.perf_counter() - start, "checkpoint_sha256": sha256(checkpoint_path)}
    write_json(output / BASELINE_REPORT, report)
    pd.DataFrame(history).to_csv(output / "mlp_learning_curve.csv", index=False)
    print(json.dumps(report, indent=2), flush=True)


def load_models(output, selection, device):
    """Check each seed file against the manifest and instantiate the frozen models."""
    config = selection["config"]
    checkpoints = sorted(selection["seed_checkpoints"], key=lambda row: row["seed"])
    if tuple(row["seed"] for row in checkpoints) != SEEDS:
        raise ValueError(f"The frozen manifest must contain seeds {SEEDS} exactly once.")

    models = {}
    for row in checkpoints:
        path = (output / row["checkpoint"]).resolve()
        if not path.is_relative_to(output.resolve()) or sha256(path) != row["sha256"]:
            raise ValueError(f"Checkpoint location or hash mismatch for seed {row['seed']}.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        expected = (HISTORY_HOURS, FORECAST_HOURS, config["hidden_size"], config["layers"])
        actual = tuple(checkpoint[key] for key in ("history_hours", "forecast_hours", "hidden_size", "layers"))
        if actual != expected or checkpoint.get("training_fraction", 1.0) != 1.0:
            raise ValueError(f"Checkpoint dimensions or training subset differ for seed {row['seed']}.")
        if checkpoint.get("seed", row["seed"]) != row["seed"]:
            raise ValueError(f"Wrong seed in checkpoint {path}.")
        # Dropout is disabled at inference and has no saved parameters.
        model = TemperatureGRU(config["hidden_size"], config["layers"]).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        models[row["seed"]] = (model, checkpoint["mean"], checkpoint["scale"])
    return models


def baseline_forecasts(baseline, x, device):
    mlp = make_mlp().to(device)
    mlp.load_state_dict(baseline["mlp_state"])
    ridge = {key: value.numpy() for key, value in baseline["ridge"].items()}
    standardized = (x[:, :, 0] - ridge["mean"]) / ridge["scale"]
    return {
        "Persistence": np.repeat(x[:, -1, :], FORECAST_HOURS, axis=1),
        "Repeat prior day": x[:, -FORECAST_HOURS:, 0],
        "Ridge regression": standardized @ ridge["weights"] + ridge["target_mean"],
        "Small MLP": predict(mlp, x, baseline["mlp_mean"], baseline["mlp_scale"], device),
    }


def calibrate(predicted, observed):
    residual = np.abs(predicted.astype(np.float64) - observed)
    count = len(residual)
    rank = min(count, math.ceil((count + 1) * INTERVAL_LEVEL))
    widths = np.partition(residual, rank - 1, axis=0)[rank - 1]
    return {"coverage": INTERVAL_LEVEL, "calibration_samples": count,
            "calibration_split": "validation", "seed": REPRESENTATIVE_SEED,
            "order_statistic_rank": rank, "absolute_error_celsius_by_lead": widths.tolist(),
            "observed_validation_coverage": float((residual <= widths).mean()),
            "interpretation": "Pointwise empirical error bands. Overlap and seasonal changes can shift coverage."}


def error_examples(predicted, observed, windows, origins):
    """Choose the highest-MAE origins whose 24-hour forecast ranges do not overlap."""
    error = predicted.astype(np.float64) - observed
    example_mae = np.abs(error).mean(axis=1)
    selected = []
    for index in np.argsort(-example_mae, kind="stable"):
        if any(abs(origins[index] - origins[other]) < pd.Timedelta(hours=FORECAST_HOURS) for other in selected):
            continue
        selected.append(index)
        if len(selected) == 12:
            break

    rows = []
    for rank, index in enumerate(selected, start=1):
        lead = int(np.abs(error[index]).argmax())
        bias = float(error[index].mean())
        rows.append({"rank": rank, "origin_utc": origins[index].isoformat(),
                     "window_mae_celsius": float(example_mae[index]), "mean_signed_error_celsius": bias,
                     "bias_direction": "warm" if bias > 0 else "cold" if bias < 0 else "neutral",
                     "worst_lead_hour": lead + 1,
                     "worst_target_utc": (origins[index] + pd.Timedelta(hours=lead + 1)).isoformat(),
                     "worst_prediction_celsius": float(predicted[index, lead]),
                     "worst_observed_celsius": float(observed[index, lead]),
                     "worst_absolute_error_celsius": float(abs(error[index, lead])),
                     "starting_temperature_celsius": float(windows[index, -1, 0]),
                     "observed_swing_celsius": float(np.ptp(observed[index])),
                     "predicted_swing_celsius": float(np.ptp(predicted[index]))})
    return rows, selected


def score(output, device):
    receipt_path = output / TEST_RECEIPT
    if receipt_path.exists() or (output / "test_summary.json").exists():
        raise SystemExit(f"Held-out evaluation has already opened in {output}. Use the saved results.")
    selection_path = output / "selection.json"
    selection = read_json(selection_path)
    baseline_checkpoint = output / BASELINE_CHECKPOINT
    baseline_report = read_json(output / BASELINE_REPORT)
    if sha256(baseline_checkpoint) != baseline_report["checkpoint_sha256"]:
        raise ValueError("Baseline checkpoint differs from its pre-test report.")
    baseline = torch.load(baseline_checkpoint, map_location="cpu", weights_only=True)
    models = load_models(output, selection, device)
    frame, _ = read_data()
    val_x, val_y, val_origins = make_sequences(frame, *SPLITS["validation"])
    gru, mean, scale = models[REPRESENTATIVE_SEED]
    val_prediction = predict(gru, val_x, mean, scale, device)
    intervals = calibrate(val_prediction, val_y)
    widths = np.array(intervals["absolute_error_celsius_by_lead"])
    origin = val_origins[-1]
    demonstration_input = pd.DataFrame({
        "timestamp_utc": utc_text(pd.date_range(end=origin, periods=HISTORY_HOURS, freq="h")),
        "temperature_c": val_x[-1, :, 0]})
    demonstration_forecast = pd.DataFrame({
        "timestamp_utc": utc_text(pd.date_range(start=origin + pd.Timedelta(hours=1), periods=FORECAST_HOURS, freq="h")),
        "observed_celsius": val_y[-1], "gru_celsius": val_prediction[-1],
        "lower_celsius": val_prediction[-1] - widths, "upper_celsius": val_prediction[-1] + widths})

    # Acquire an exclusive receipt before making or scoring any held-out target windows.
    receipt = {"status": "opened", "opened_at_utc": datetime.now(timezone.utc).isoformat(),
               "selection_sha256": sha256(selection_path),
               "baseline_sha256": baseline_report["checkpoint_sha256"],
               "selected_run_id": selection["selected_run_id"], "test_range_utc": list(SPLITS["test"])}
    with receipt_path.open("x", encoding="utf-8") as file:
        json.dump(receipt, file, indent=2)
        file.write("\n")

    x, y, origins = make_sequences(frame, *SPLITS["test"])
    all_forecasts = [(name, None, prediction) for name, prediction in baseline_forecasts(baseline, x, device).items()]
    gru_predictions = {seed: predict(model, x, center, spread, device)
                       for seed, (model, center, spread) in models.items()}
    all_forecasts.extend(("GRU", seed, prediction) for seed, prediction in gru_predictions.items())
    scores, leads = [], []
    for name, seed, prediction in all_forecasts:
        mae, rmse = error_metrics(prediction, y)
        scores.append({"model": name, "seed": seed, "test_windows": len(x),
                       "mae_celsius": mae, "rmse_celsius": rmse})
        for index in range(FORECAST_HOURS):
            mae, rmse = error_metrics(prediction[:, index], y[:, index])
            leads.append({"model": name, "seed": seed, "lead_hour": index + 1,
                          "mae_celsius": mae, "rmse_celsius": rmse})

    gru_scores = [row for row in scores if row["model"] == "GRU"]
    rep_score = next(row for row in gru_scores if row["seed"] == REPRESENTATIVE_SEED)
    aggregate = {}
    for metric in ("mae", "rmse"):
        values = [row[f"{metric}_celsius"] for row in gru_scores]
        aggregate[f"{metric}_mean_celsius"] = float(np.mean(values))
        aggregate[f"{metric}_sd_celsius"] = float(np.std(values, ddof=1))
    prediction = gru_predictions[REPRESENTATIVE_SEED]
    examples, indices = error_examples(prediction, y, x, origins)
    if not 10 <= len(examples) <= 20:
        raise ValueError("The held-out data do not contain ten distinct forecast ranges for error analysis.")
    residual = np.abs(prediction.astype(np.float64) - y)
    covered = residual <= widths
    summary = {
        "split": "test", "test_windows": len(x), "scored_temperature_values": int(y.size),
        "selected_run_id": selection["selected_run_id"], "representative_seed": REPRESENTATIVE_SEED,
        "representative_gru": rep_score, "gru_three_seed": aggregate, "scores": scores,
        "interval_coverage_test": {"overall": float(covered.mean()), "by_lead": covered.mean(axis=0).tolist()},
        "error_analysis": {
            "selection": "Highest 24-hour MAE among greedily selected non-overlapping forecast target ranges.",
            "examples": len(examples), "warm_bias_examples": sum(row["bias_direction"] == "warm" for row in examples),
            "cold_bias_examples": sum(row["bias_direction"] == "cold" for row in examples),
            "understated_swing_examples": sum(row["predicted_swing_celsius"] < row["observed_swing_celsius"] for row in examples),
            "median_test_window_mae_celsius": float(np.median(residual.mean(axis=1))),
            "median_selected_window_mae_celsius": float(np.median([row["window_mae_celsius"] for row in examples])),
            "mae_hour_1_celsius": float(residual[:, 0].mean()), "mae_hour_24_celsius": float(residual[:, -1].mean()),
            "worst_case": examples[0]},
        "demo_origin_utc": origin.isoformat(), "selection_sha256": receipt["selection_sha256"],
    }
    worst = indices[0]
    worst_forecast = pd.DataFrame({
        "timestamp_utc": utc_text(pd.date_range(start=origins[worst] + pd.Timedelta(hours=1), periods=FORECAST_HOURS, freq="h")),
        "observed_celsius": y[worst], "gru_celsius": prediction[worst],
        "lower_celsius": prediction[worst] - widths, "upper_celsius": prediction[worst] + widths})

    with TemporaryDirectory(prefix=".held-out-", dir=output) as temporary:
        staged = Path(temporary)
        tables = {"test_metrics.csv": scores, "test_by_lead.csv": leads, "error_examples.csv": examples,
                  "largest_error_forecast.csv": worst_forecast, "demo_input.csv": demonstration_input,
                  "demo_forecast.csv": demonstration_forecast}
        for filename, table in tables.items():
            pd.DataFrame(table).to_csv(staged / filename, index=False)
        write_json(staged / "forecast_intervals.json", intervals)
        write_json(staged / "test_summary.json", summary)
        for path in staged.iterdir():
            path.replace(output / path.name)
    receipt.update(status="completed", completed_at_utc=datetime.now(timezone.utc).isoformat(),
                   test_windows=len(x), scored_temperature_values=int(y.size),
                   summary_sha256=sha256(output / "test_summary.json"))
    write_json(receipt_path, receipt)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit-baseline", "score"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/final"))
    parser.add_argument("--cpu", action="store_true", help="Force CPU for scoring.")
    args = parser.parse_args()
    if args.command == "fit-baseline":
        fit_baseline(args.output_dir)
        return
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    if device.type == "cpu":
        torch.set_num_threads(4)
    score(args.output_dir, device)


if __name__ == "__main__":
    main()
