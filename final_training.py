"""Select a GRU on validation and freeze checkpoints for a separate test pass."""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from pilot import SPLITS, read_data
from sequence_pilot import FORECAST_HOURS, HISTORY_HOURS, TemperatureGRU, make_sequences, train_epoch


@dataclass(frozen=True)
class RunConfig:
    learning_rate: float = 0.001
    optimizer: str = "Adam"
    batch_size: int = 32
    hidden_size: int = 256
    layers: int = 3
    head_dropout: float = 0.1
    max_epochs: int = 8
    patience: int = 4


REFERENCE = RunConfig()
EXPERIMENTS = (
    ("E01", "Reference GRU", REFERENCE),
    ("E02", "Learning rate 0.0003", replace(REFERENCE, learning_rate=0.0003)),
    ("E03", "Learning rate 0.003", replace(REFERENCE, learning_rate=0.003)),
    ("E04", "SGD with momentum 0.9", replace(REFERENCE, optimizer="SGD with momentum")),
    ("E05", "128 hidden units", replace(REFERENCE, hidden_size=128)),
    ("E06", "Output dropout 0.3", replace(REFERENCE, head_dropout=0.3)),
)
SEEDS = (11, 22, 33)


@torch.inference_mode()
def validation_errors(model, loader, device, scale):
    """Return comparable MSE and MAE after undoing the training scaler."""
    model.eval()
    totals = torch.zeros(2, device=device)
    for inputs, targets in loader:
        error = model(inputs.to(device)) - targets.to(device)
        totals[0] += error.square().sum()
        totals[1] += error.abs().sum()
    mse, mae = totals.cpu().tolist()
    count = len(loader.dataset) * FORECAST_HOURS
    return mse * scale**2 / count, mae * scale / count


def fit(run_id, note, config, seed, data, mean, scale, device, runs_dir, resume=False):
    """Fit one independent initialization with a training-only scaler."""
    directory = runs_dir / run_id
    if resume and (directory / "summary.json").is_file():
        row = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        expected = {"run_id": run_id, "RUN_NOTE": note, "seed": seed, **asdict(config)}
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Saved run {run_id} does not match the requested configuration.")
        history = (pd.read_csv(directory / "learning_curve.csv").to_dict(orient="records")
                   if row["epochs_run"] else [])
        if len(history) != row["epochs_run"]:
            raise ValueError(f"Saved run {run_id} is incomplete.")
        if history:
            best = torch.load(directory / "best_checkpoint.pt", map_location="cpu", weights_only=True)
            if (best["config"], best["seed"], best["mean"], best["scale"], best["epoch"]) != (
                    asdict(config), seed, mean, scale, row["best_epoch"]):
                raise ValueError(f"Saved checkpoint for {run_id} does not match its settings and training scaler.")
        row.setdefault("status", "completed")
        row.setdefault("stop_reason", "epoch cap" if len(history) == config.max_epochs else "early stopping")
        row.setdefault("failed_epoch", None)
        print(f"Reused completed {run_id} from {directory}", flush=True)
        return row, history

    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train = DataLoader(data["train"], batch_size=config.batch_size, shuffle=True, generator=generator)
    validation = DataLoader(data["validation"], batch_size=config.batch_size)
    model = TemperatureGRU(config.hidden_size, config.layers, head_dropout=config.head_dropout).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if config.optimizer == "SGD with momentum":
        optimizer = torch.optim.SGD(model.parameters(), lr=config.learning_rate, momentum=0.9)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    directory.mkdir(parents=True, exist_ok=True)
    best_mae, best_epoch = float("inf"), 0
    history = []
    status, stop_reason, failed_epoch = "completed", "epoch cap", None
    failed_train_seconds, failed_val_seconds = 0.0, 0.0

    for epoch in range(1, config.max_epochs + 1):
        start = time.perf_counter()
        train_mse = train_epoch(model, train, optimizer, device) * scale**2
        training_seconds = time.perf_counter() - start
        start = time.perf_counter()
        val_mse, val_mae = validation_errors(model, validation, device, scale)
        validation_seconds = time.perf_counter() - start
        if not np.isfinite([train_mse, val_mse, val_mae]).all():
            status, stop_reason, failed_epoch = "diverged", "non-finite loss", epoch
            failed_train_seconds, failed_val_seconds = training_seconds, validation_seconds
            print(f"{run_id} stopped with non-finite loss in epoch {epoch}.", flush=True)
            break
        history.append({"run_id": run_id, "seed": seed, "epoch": epoch,
                        "training_mse_celsius_squared": train_mse, "validation_mse_celsius_squared": val_mse,
                        "validation_mae_celsius": val_mae, "training_seconds": training_seconds,
                        "validation_seconds": validation_seconds})
        checkpoint = {
            "model_state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()},
            "mean": mean, "scale": scale, "history_hours": HISTORY_HOURS, "forecast_hours": FORECAST_HOURS,
            "hidden_size": config.hidden_size, "layers": config.layers, "head_dropout": config.head_dropout,
            "epoch": epoch, "training_fraction": 1.0, "seed": seed, "config": asdict(config),
        }
        latest = directory / "latest_checkpoint.pt"
        torch.save(checkpoint, latest)
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            shutil.copyfile(latest, directory / "best_checkpoint.pt")
        pd.DataFrame(history).to_csv(directory / "learning_curve.csv", index=False)
        print(f"{run_id} E{epoch}: loss={train_mse:.3f} celsius^2, val loss={val_mse:.3f} celsius^2, "
              f"val MAE={val_mae:.4f} celsius, train {training_seconds:.1f}s", flush=True)
        if epoch - best_epoch >= config.patience:
            stop_reason = "early stopping"
            break

    row = {"run_id": run_id, "RUN_NOTE": note, "seed": seed, **asdict(config), "parameters": parameters,
           "best_validation_mae_celsius": best_mae if best_epoch else None, "best_epoch": best_epoch,
           "epochs_run": len(history), "status": status, "stop_reason": stop_reason, "failed_epoch": failed_epoch,
           "training_time_seconds": sum(r["training_seconds"] for r in history) + failed_train_seconds,
           "validation_time_seconds": sum(r["validation_seconds"] for r in history) + failed_val_seconds}
    (directory / "summary.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return row, history


def main(args):
    output_dir = args.output_dir
    if (output_dir / "selection.json").exists():
        raise FileExistsError("A frozen selection already exists here. To reproduce, use a separate output directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    hardware = torch.cuda.get_device_name() if device.type == "cuda" else platform.processor()
    print(f"{device}: {hardware}", flush=True)
    frame, _ = read_data()
    training_x, training_y, _ = make_sequences(frame, *SPLITS["train"])
    validation_x, validation_y, _ = make_sequences(frame, *SPLITS["validation"])
    mean, scale = float(training_x.mean()), float(training_x.std()) or 1.0
    train = TensorDataset(torch.from_numpy((training_x - mean) / scale), torch.from_numpy((training_y - mean) / scale))
    validation = TensorDataset(torch.from_numpy((validation_x - mean) / scale),
                               torch.from_numpy((validation_y - mean) / scale))
    data = {"train": train, "validation": validation}
    print(f"Training windows {len(train):,}, validation windows {len(validation):,}", flush=True)

    experiments, curves = [], []
    for run_id, note, config in EXPERIMENTS:
        row, history = fit(run_id, note, config, SEEDS[0], data, mean, scale, device, args.runs_dir, args.resume)
        experiments.append(row)
        curves.extend(history)
        pd.DataFrame(experiments).to_csv(output_dir / "experiments.csv", index=False)
        pd.DataFrame(curves).to_csv(output_dir / "experiment_learning_curves.csv", index=False)

    eligible = [row for row in experiments if row["status"] == "completed"]
    choice = min(eligible, key=lambda row: (row["best_validation_mae_celsius"], row["run_id"]))
    selected_id = choice["run_id"]
    config = next(config for run_id, _, config in EXPERIMENTS if run_id == selected_id)
    print(f"Selected {selected_id} by validation MAE: {choice['best_validation_mae_celsius']:.4f} celsius", flush=True)
    seed_rows, seed_curves, checkpoints = [], [], []
    for seed in SEEDS:
        run_id = f"F{seed}"
        row, history = fit(run_id, f"Repeat selected {selected_id} with seed {seed}", config, seed,
                           data, mean, scale, device, args.runs_dir, args.resume)
        if row["status"] != "completed":
            raise RuntimeError(f"The selected configuration diverged during independent repeat {run_id}.")
        seed_rows.append(row)
        seed_curves.extend(history)
        filename = "sequence_checkpoint.pt" if seed == SEEDS[0] else f"seed{seed}_checkpoint.pt"
        dest = output_dir / filename
        shutil.copyfile(args.runs_dir / run_id / "best_checkpoint.pt", dest)
        checkpoints.append({"seed": seed, "checkpoint": filename,
                            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                            "best_epoch": row["best_epoch"], "validation_mae_celsius": row["best_validation_mae_celsius"]})
    pd.DataFrame(seed_rows).to_csv(output_dir / "final_training_runs.csv", index=False)
    pd.DataFrame(seed_curves).to_csv(output_dir / "final_learning_curves.csv", index=False)
    selection = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selection_metric": "lowest validation MAE in Celsius at seed 11",
        "selected_run_id": selected_id, "selected_run_note": choice["RUN_NOTE"],
        "selected_validation_mae_celsius": choice["best_validation_mae_celsius"],
        "config": asdict(config), "representative_seed": SEEDS[0], "seed_checkpoints": checkpoints,
        "training_windows": len(train), "validation_windows": len(validation), "hardware": hardware,
        "device": device.type, "input_hours": HISTORY_HOURS, "forecast_hours": FORECAST_HOURS,
        "parameters": choice["parameters"],
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                     "torch": str(torch.__version__), "cuda": torch.version.cuda},
    }
    (output_dir / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(selection, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/final"))
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/final_runs"))
    parser.add_argument("--resume", action="store_true", help="Reuse complete runs from the same data and configuration.")
    parser.add_argument("--cpu", action="store_true")
    main(parser.parse_args())
