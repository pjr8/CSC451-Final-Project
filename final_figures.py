"""Render the published learning and error figures from saved evaluation outputs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


INK, MUTED, TEAL, CORAL, GRID = "#172B38", "#536C79", "#007B83", "#B9442C", "#D8E2E6"


def prepare(axis):
    axis.set_axisbelow(True)
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(length=0, labelcolor=MUTED)
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    axis.margins(x=0.02)


def save(figure, directory, name):
    figure.savefig(directory / name, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(figure)


def learning_curves(directory, selection):
    """Show the reference and selected repeat using the same loss units."""
    experiments = pd.read_csv(directory / "experiment_learning_curves.csv")
    final = pd.read_csv(directory / "final_learning_curves.csv")
    final = final[final.seed == selection["representative_seed"]]
    runs = [(f"Selected GRU (seed {selection['representative_seed']})", final)]
    if selection["selected_run_id"] != "E01":
        runs.insert(0, ("Reference GRU (seed 11)", experiments[experiments.run_id == "E01"]))
    ymax = 1.08 * max(rows[["training_mse_celsius_squared", "validation_mse_celsius_squared"]].to_numpy().max()
                      for _, rows in runs)
    figure, axes = plt.subplots(1, len(runs), figsize=(8.8, 3.7), sharey=True, layout="constrained")
    for axis, (title, rows) in zip(np.atleast_1d(axes), runs):
        prepare(axis)
        axis.set_title(title, fontweight="bold", loc="left", pad=8)
        axis.plot(rows.epoch, rows.training_mse_celsius_squared, color=TEAL, marker="o", label="Training MSE")
        axis.plot(rows.epoch, rows.validation_mse_celsius_squared, color=CORAL, marker="o", label="Validation MSE")
        best = rows.loc[rows.validation_mae_celsius.idxmin(), "epoch"]
        axis.axvline(best, color=MUTED, linestyle=":", linewidth=1.2, label="Best validation MAE")
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_ylim(0, ymax)
    np.atleast_1d(axes)[0].set_ylabel("Mean squared error (°C²)")
    handles, labels = np.atleast_1d(axes)[-1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", ncols=3, frameon=False, fontsize=9)
    save(figure, directory, "learning_curves.png")


def test_lead_errors(directory, selection):
    leads = pd.read_csv(directory / "test_by_lead.csv")
    figure, axis = plt.subplots(figsize=(8.8, 3.7), layout="constrained")
    prepare(axis)
    seed = selection["representative_seed"]
    series = [
        (f"GRU (seed {seed})", leads[(leads.model == "GRU") & (leads.seed == seed)], TEAL, "-"),
        ("Ridge regression", leads[leads.model == "Ridge regression"], CORAL, "--"),
        ("Repeat prior day", leads[leads.model == "Repeat prior day"], MUTED, ":"),
    ]
    for name, rows, color, style in series:
        axis.plot(rows.lead_hour, rows.mae_celsius, label=name, color=color, linestyle=style, linewidth=2.2)
    axis.set(title="Held-out forecast error by hour ahead", xlabel="Forecast lead (hours)",
             ylabel="Mean absolute error (°C)", xlim=(1, 24), ylim=(0, None), xticks=[1, 6, 12, 18, 24])
    axis.title.set_fontweight("bold")
    axis.legend(frameon=False, loc="lower right", fontsize=9)
    save(figure, directory, "test_error_by_lead.png")


def largest_error(directory, representative_seed):
    rows = pd.read_csv(directory / "largest_error_forecast.csv")
    hours = np.arange(1, len(rows) + 1)
    figure, axis = plt.subplots(figsize=(8.8, 3.7), layout="constrained")
    prepare(axis)
    axis.fill_between(hours, rows.lower_celsius, rows.upper_celsius, color=TEAL, alpha=0.13,
                      label="Validation-calibrated error band")
    axis.plot(hours, rows.gru_celsius, color=TEAL, label=f"GRU (seed {representative_seed})", linewidth=2.25)
    axis.plot(hours, rows.observed_celsius, color=CORAL, label="Observed", linewidth=2.25)
    origin = pd.Timestamp(rows.timestamp_utc.iloc[0]) - pd.Timedelta(hours=1)
    axis.set(title=f"Largest test miss  ·  Origin {origin:%b %d, %Y at %H:%M} UTC", xlabel="Forecast lead (hours)",
             ylabel="Temperature (°C)", xlim=(1, 24), xticks=[1, 6, 12, 18, 24])
    axis.title.set_fontweight("bold")
    axis.legend(frameon=False, loc="best", fontsize=9)
    save(figure, directory, "largest_error_forecast.png")


def main(directory):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK,
                         "axes.titlecolor": INK, "text.color": INK, "figure.facecolor": "white"})
    selection = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    learning_curves(directory, selection)
    test_lead_errors(directory, selection)
    largest_error(directory, selection["representative_seed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results/final"))
    main(parser.parse_args().results_dir)
