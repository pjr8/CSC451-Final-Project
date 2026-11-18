"""Compare the progress checkpoint and three baselines on validation windows only."""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from pilot import SPLITS, read_data
from sequence_pilot import FORECAST_HOURS, HISTORY_HOURS, TemperatureGRU, make_sequences


def ridge_forecast(train_x, train_y, validation_x, penalty=1.0):
    """Fit independent ridge outputs with a shared design matrix and intercept."""
    train = train_x.squeeze(-1).astype(np.float64)
    validation = validation_x.squeeze(-1).astype(np.float64)
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale == 0] = 1
    train = (train - mean) / scale
    validation = (validation - mean) / scale
    target_mean = train_y.mean(axis=0, dtype=np.float64)
    gram = train.T @ train + penalty * np.eye(train.shape[1])
    coefficients = np.linalg.solve(gram, train.T @ (train_y - target_mean))
    return validation @ coefficients + target_mean


@torch.inference_mode()
def gru_forecast(checkpoint_path, validation_x):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["training_fraction"] != 1.0:
        raise ValueError("Compare checkpoints trained on all training windows.")
    if (checkpoint["history_hours"], checkpoint["forecast_hours"]) != (HISTORY_HOURS, FORECAST_HOURS):
        raise ValueError("Checkpoint and validation windows use different horizons.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TemperatureGRU(checkpoint["hidden_size"], checkpoint["layers"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    mean, scale = checkpoint["mean"], checkpoint["scale"]
    inputs = torch.from_numpy((validation_x - mean) / scale)
    batches = DataLoader(TensorDataset(inputs), batch_size=32)
    predictions = [model(batch.to(device)).cpu().numpy() * scale + mean for batch, in batches]
    return np.concatenate(predictions), checkpoint["epoch"]


def utc_text(times):
    return times.strftime("%Y-%m-%dT%H:%M:%SZ")


def error_metrics(predicted, observed):
    error = predicted.astype(np.float64) - observed
    return float(np.abs(error).mean()), float(np.sqrt(np.square(error).mean()))


def main(args):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame, _ = read_data()
    train_x, train_y, _ = make_sequences(frame, *SPLITS["train"])
    val_x, val_y, origins = make_sequences(frame, *SPLITS["validation"])
    if not len(train_x) or not len(val_x):
        raise ValueError("Training and validation must both have complete windows.")

    predictions = {
        "Persistence": np.repeat(val_x[:, -1, :], FORECAST_HOURS, axis=1),
        "Repeat prior day": val_x[:, -FORECAST_HOURS:, 0],
        "Ridge regression": ridge_forecast(train_x, train_y, val_x),
    }
    run_notes = {
        "Persistence": "Repeat the last observed temperature at all 24 leads.",
        "Repeat prior day": "Repeat the last 24 observed temperatures in order.",
        "Ridge regression": "Fit 24 ridge outputs on the 336 lagged inputs with fixed alpha 1.0.",
    }
    training_report = None
    best_epoch = None
    if args.training_dir:
        training_report = json.loads((args.training_dir / "sequence_report.json").read_text(encoding="utf-8"))
        predictions["GRU"], best_epoch = gru_forecast(args.training_dir / "sequence_checkpoint.pt", val_x)
        if best_epoch != training_report["best_epoch"]:
            raise ValueError("Checkpoint epoch and training report disagree.")
        reported_mae = training_report["history"][best_epoch - 1]["validation_mae_celsius"]
        if abs(error_metrics(predictions["GRU"], val_y)[0] - reported_mae) > 0.001:
            raise ValueError("Validation replay differs from the training report.")
        run_notes["GRU"] = "Train the proposal GRU on all training windows and select the minimum validation MAE epoch."

    scores, leads = [], []
    for name, prediction in predictions.items():
        if prediction.shape != val_y.shape or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid predictions for {name}.")
        mae, rmse = error_metrics(prediction, val_y)
        scores.append({"model": name, "mae_celsius": mae, "rmse_celsius": rmse,
                       "validation_windows": len(val_y), "forecast_hours": FORECAST_HOURS})
        for step in range(FORECAST_HOURS):
            lead_mae, lead_rmse = error_metrics(prediction[:, step], val_y[:, step])
            leads.append({"model": name, "lead_hour": step + 1, "mae_celsius": lead_mae,
                          "rmse_celsius": lead_rmse})

    pd.DataFrame(scores).to_csv(args.output_dir / "validation_metrics.csv", index=False)
    pd.DataFrame(leads).to_csv(args.output_dir / "validation_by_lead.csv", index=False)
    pd.DataFrame([
        {"run_id": f"progress-{i:02d}", "model": row["model"], "split": "validation",
         "train_windows": len(train_x) if row["model"] in {"Ridge regression", "GRU"} else 0,
         "validation_windows": len(val_x), "epochs_run": training_report["epochs_completed"] if row["model"] == "GRU" else "",
         "selected_epoch": best_epoch if row["model"] == "GRU" else "",
         "seed": training_report["seed"] if row["model"] == "GRU" else "",
         "mae_celsius": row["mae_celsius"], "rmse_celsius": row["rmse_celsius"],
         "RUN_NOTE": run_notes[row["model"]]}
        for i, row in enumerate(scores, start=1)
    ]).to_csv(args.output_dir / "experiments.csv", index=False)

    summary = {"split": "validation", "training_windows": len(train_x), "validation_windows": len(val_x),
               "scored_temperature_values": int(val_y.size), "scores": scores}
    if training_report:
        history = pd.DataFrame(training_report["history"])
        history["training_rmse_celsius"] = np.sqrt(history["training_mse_standardized"]) * training_report["scaling"]["std_celsius"]
        history.to_csv(args.output_dir / "gru_learning_curve.csv", index=False)
        origin = origins[0]
        input_times = pd.date_range(end=origin, periods=HISTORY_HOURS, freq="h")
        target_times = pd.date_range(start=origin + pd.Timedelta(hours=1), periods=FORECAST_HOURS, freq="h")
        pd.DataFrame({"timestamp_utc": utc_text(input_times), "temperature_c": val_x[0, :, 0]}).to_csv(
            args.output_dir / "validation_example.csv", index=False)
        pd.DataFrame({"timestamp_utc": utc_text(target_times), "observed_celsius": val_y[0],
                      "gru_celsius": predictions["GRU"][0],
                      "ridge_celsius": predictions["Ridge regression"][0]}).to_csv(
            args.output_dir / "validation_example_forecast.csv", index=False)
        gru = predictions["GRU"]
        errors = np.abs(gru - val_y)
        worst = int(errors[:, -1].argmax())
        summary.update({"best_gru_epoch": best_epoch, "epochs_completed": training_report["epochs_completed"],
                        "hardware": training_report["hardware"], "demo_origin_utc": origin.isoformat(),
                        "gru_mae_by_lead_celsius": errors.mean(axis=0, dtype=np.float64).tolist(),
                        "gru_mae_hours_1_to_6_celsius": float(errors[:, :6].mean()),
                        "gru_mae_hours_19_to_24_celsius": float(errors[:, -6:].mean()),
                        "largest_hour_24_error": {"origin_utc": origins[worst].isoformat(),
                                                  "latest_input_celsius": float(val_x[worst, -1, 0]),
                                                  "observed_celsius": float(val_y[worst, -1]),
                                                  "predicted_celsius": float(gru[worst, -1])}})
        if args.training_dir.resolve() != args.output_dir.resolve():
            for filename in ("sequence_report.json", "sequence_checkpoint.pt"):
                shutil.copyfile(args.training_dir / filename, args.output_dir / filename)
    (args.output_dir / "validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, help="Directory containing sequence_pilot.py outputs.")
    parser.add_argument("--output-dir", type=Path, required=True)
    main(parser.parse_args())
