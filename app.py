"""Streamlit demo for the Hartford Bradley 24-hour temperature forecast."""

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from sequence_pilot import FORECAST_HOURS, HISTORY_HOURS, TemperatureGRU


APP_ROOT = Path(__file__).resolve().parent
PROGRESS = APP_ROOT / "results" / "progress_2026-11-18"
PILOT = APP_ROOT / "results" / "sequence"


def read_history(source):
    data = pd.read_csv(source)
    if list(data.columns) != ["timestamp_utc", "temperature_c"]:
        raise ValueError("Use the columns timestamp_utc and temperature_c, in that order.")
    if len(data) != HISTORY_HOURS:
        raise ValueError(f"Upload exactly {HISTORY_HOURS} hourly readings.")
    timestamp_text = data["timestamp_utc"].astype(str).str.strip()
    if not timestamp_text.str.endswith(("Z", "+00:00")).all():
        raise ValueError("Use UTC timestamps ending in Z or +00:00.")
    timestamps = pd.to_datetime(timestamp_text, format="ISO8601", utc=True, errors="coerce")
    if (timestamps.isna().any() or not timestamps.eq(timestamps.dt.floor("h")).all()
            or not timestamps.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()):
        raise ValueError("Use consecutive timestamps on the hour, oldest first.")
    temperatures = pd.to_numeric(data["temperature_c"], errors="coerce").to_numpy(np.float32)
    if not np.isfinite(temperatures).all():
        raise ValueError("Each temperature must be a finite number in Celsius.")
    return pd.Series(temperatures, index=pd.DatetimeIndex(timestamps), name="temperature_c")


@st.cache_resource(show_spinner=False)
def load_model(path, modified_ns):
    # modified_ns invalidates the cache when a checkpoint is replaced.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["history_hours"], state["forecast_hours"]) != (HISTORY_HOURS, FORECAST_HOURS):
        raise ValueError("The checkpoint does not match this forecast window.")
    model = TemperatureGRU(state["hidden_size"], state["layers"], state["forecast_hours"])
    model.load_state_dict(state["model_state_dict"])
    return model.eval(), float(state["mean"]), float(state["scale"]), state["epoch"]


def forecast(history, model, mean, scale):
    inputs = torch.from_numpy((history.to_numpy() - mean) / scale).reshape(1, HISTORY_HOURS, 1)
    with torch.inference_mode():
        values = model(inputs).squeeze(0).numpy() * scale + mean
    if not np.isfinite(values).all():
        raise ValueError("The model could not forecast these temperatures.")
    times = pd.date_range(history.index[-1] + pd.Timedelta(hours=1), periods=FORECAST_HOURS, freq="h")
    return pd.Series(values, index=times, name="temperature_c")


def draw_forecast(history, prediction):
    plot_data = pd.concat([
        history.tail(48).rename_axis("timestamp").reset_index().assign(series="Observed"),
        prediction.rename_axis("timestamp").reset_index().assign(series="Forecast"),
    ])
    plot_data["utc"] = plot_data["timestamp"].dt.strftime("%b %d %H:%M")
    chart = alt.Chart(plot_data).mark_line(strokeWidth=3).encode(
        x=alt.X("timestamp:T", title="Time (UTC)", scale=alt.Scale(type="utc")),
        y=alt.Y("temperature_c:Q", title="Temperature (°C)", scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", title=None,
                        scale=alt.Scale(domain=["Observed", "Forecast"], range=["#687A8E", "#147B74"])),
        tooltip=[alt.Tooltip("utc:N", title="UTC"),
                 alt.Tooltip("temperature_c:Q", title="Temperature (°C)", format=".1f")],
    ).properties(height=310)
    st.altair_chart(chart)


def main():
    st.set_page_config(page_title="Hartford Bradley temperature forecast", layout="wide")
    st.title("Hartford Bradley temperature forecast")
    st.caption("NOAA station USW00014740 · 14 days of hourly readings · 24-hour forecast")

    progress_checkpoint = PROGRESS / "sequence_checkpoint.pt"
    checkpoint = progress_checkpoint if progress_checkpoint.is_file() else PILOT / "pilot_checkpoint.pt"
    validation_sample = PROGRESS / "validation_example.csv"
    sample = validation_sample if validation_sample.is_file() else PILOT / "example_input.csv"
    sample_label = "Validation example" if sample == validation_sample else "Historical training example"

    selection = st.radio("Temperature history", [sample_label, "Upload a CSV"], horizontal=True)
    if selection == "Upload a CSV":
        source = st.file_uploader("Hourly readings", type=["csv"],
                                  help="336 rows with timestamp_utc and temperature_c columns.")
        if source is None:
            st.info("Upload 336 consecutive hourly readings in °C to generate a forecast.")
            return
    else:
        source = sample

    try:
        history = read_history(source)
        model, mean, scale, epoch = load_model(checkpoint, checkpoint.stat().st_mtime_ns)
        prediction = forecast(history, model, mean, scale)
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"Unable to generate forecast. {error}")
        return

    st.subheader("Next 24 hours")
    st.caption(f"Forecast origin · {history.index[-1]:%b %d, %Y at %H:%M UTC}")
    low, high = st.columns(2)
    low.metric("Forecast low", f"{prediction.min():.1f} °C")
    high.metric("Forecast high", f"{prediction.max():.1f} °C")
    draw_forecast(history, prediction)
    output = prediction.rename_axis("timestamp_utc").reset_index()
    output["timestamp_utc"] = output["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    st.download_button("Download forecast CSV", output.to_csv(index=False), "forecast.csv", "text/csv")
    checkpoint_label = "Progress checkpoint" if checkpoint == progress_checkpoint else "Early pilot checkpoint"
    st.caption(f"{checkpoint_label} · epoch {epoch} · GRU inference on CPU")


if __name__ == "__main__":
    main()
