"""Bradley Forecast, a CPU Streamlit app for the 24-hour GRU."""

import hashlib
import json
import re
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from sequence_pilot import FORECAST_HOURS, HISTORY_HOURS, TemperatureGRU


APP_ROOT = Path(__file__).resolve().parent
FINAL = APP_ROOT / "results" / "final"
PROGRESS = APP_ROOT / "results" / "progress_2026-11-18"
PILOT = APP_ROOT / "results" / "sequence"
RELEASE_CHECKPOINT = (
    "https://github.com/pjr8/CSC451-Final-Project/releases/download/"
    "final-2026-12-07/sequence_checkpoint.pt"
)
MAX_CHECKPOINT_BYTES = 32 * 1024 * 1024
MAX_UPLOAD_BYTES = 1024 * 1024
OBSERVED, FORECAST, BAND = "#697c81", "#08725b", "#cce6da"
INK, MUTED, GRID = "#192e30", "#4f6669", "#dae5e1"
FORECAST_STYLES = """
<style>
  .block-container { max-width: 1160px; padding-top: 2.75rem; padding-bottom: 3rem; }
  .station-header { margin-bottom: .45rem; }
  .station-header h1 { color: #163630; font-size: clamp(2.4rem, 5.4vw, 4.5rem);
    font-weight: 760; line-height: 1.02; letter-spacing: -.075em; padding: .3rem 0 .55rem; }
  .station-header p { margin: 0; color: #41595c; font-size: 1.02rem; }
  .station-kicker { color: #08725b; font-weight: 720; letter-spacing: .10em;
    font-size: .72rem; text-transform: uppercase; }
  .forecast-header { padding-top: .9rem; border-top: 1px solid #d5e2dc; }
  .forecast-header h2 { color: #163630; font-size: clamp(1.4rem, 2.6vw, 1.9rem);
    letter-spacing: -.045em; line-height: 1.05; padding: 0 0 .35rem; margin: 0; }
  .forecast-header p { margin: 0; color: #41595c; font-size: .9rem; }
  .forecast-extremes { display: flex; gap: clamp(1.25rem, 5vw, 4.25rem);
    padding: .1rem 0 .5rem; }
  .forecast-extremes dl { margin: 0; }
  .forecast-extremes dt { color: #41595c; margin: 0 0 .25rem; font-size: .81rem; }
  .forecast-extremes dd { color: #08725b; margin: 0; font-size: clamp(1.65rem, 4.1vw, 2.7rem);
    letter-spacing: -.055em; font-weight: 690; line-height: 1.04; }
  .forecast-key { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem 1.15rem;
    color: #41595c; font-size: .79rem; }
  .forecast-key span { display: inline-flex; align-items: center; gap: .35rem; }
  .forecast-key i { width: 1rem; height: .18rem; border-radius: 2px; display: inline-block; }
  .forecast-key i.band { height: .54rem; }
  @media (max-width: 640px) {
    .block-container { padding: 2.45rem 1.1rem 2rem; }
    .station-header p { font-size: .9rem; }
  }
</style>
"""


def read_history(source):
    """Validate a complete, chronologically ordered history in UTC and Celsius."""
    try:
        data = pd.read_csv(source)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as error:
        raise ValueError("Open the example CSV to check the file format.") from error
    if list(data.columns) != ["timestamp_utc", "temperature_c"]:
        raise ValueError("Use the columns timestamp_utc and temperature_c, in that order.")
    if len(data) != HISTORY_HOURS:
        raise ValueError(f"Use exactly {HISTORY_HOURS} readings. This file has {len(data)}.")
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


def artifact_paths():
    """Use the final model and its documented sample as soon as they are published."""
    final_checkpoint = FINAL / "sequence_checkpoint.pt"
    if any((FINAL / name).is_file() for name in (
        "sequence_checkpoint.pt", "checkpoint.sha256", "test_summary.json"
    )):
        sample = FINAL / "demo_input.csv"
        if not sample.is_file():
            sample = PROGRESS / "validation_example.csv"
        return final_checkpoint, sample, True
    progress_checkpoint = PROGRESS / "sequence_checkpoint.pt"
    if progress_checkpoint.is_file():
        return progress_checkpoint, PROGRESS / "validation_example.csv", False
    return PILOT / "pilot_checkpoint.pt", PILOT / "example_input.csv", False


def expected_checksum(path):
    tokens = path.read_text(encoding="utf-8-sig").split()
    if not tokens or not re.fullmatch(r"[a-fA-F0-9]{64}", tokens[0]):
        raise ValueError("The final model checksum is invalid.")
    return tokens[0].lower()


def verified_release_bytes(checksum):
    """Verify the release asset before handing it to the PyTorch loader."""
    with urlopen(RELEASE_CHECKPOINT, timeout=15) as response:
        payload = response.read(MAX_CHECKPOINT_BYTES + 1)
    if len(payload) > MAX_CHECKPOINT_BYTES or hashlib.sha256(payload).hexdigest() != checksum:
        raise ValueError("The downloaded model failed its checksum. Use the bundled model instead.")
    return payload


@st.cache_resource(show_spinner=False)
def load_model(path, modified_ns, checksum=None):
    # The modification time and checksum refresh the cache after a model replacement.
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if path.is_file():
        if checksum and hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError("The local model failed its checksum. Restore the published model file.")
        state = torch.load(path, map_location="cpu", weights_only=True)
    elif checksum:
        try:
            payload = verified_release_bytes(checksum)
        except OSError as error:
            raise ValueError("The model download is unavailable. Place the release checkpoint in results/final and retry.") from error
        state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    else:
        raise ValueError("The checkpoint is missing. Restore the model file and its published checksum.")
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


def read_calibration(path):
    if not path.is_file():
        return None
    metadata = json.loads(path.read_text(encoding="utf-8"))
    errors = np.asarray(metadata["absolute_error_celsius_by_lead"], dtype=float)
    coverage, samples = float(metadata["coverage"]), int(metadata["calibration_samples"])
    if (errors.shape != (FORECAST_HOURS,) or not np.isfinite(errors).all()
            or (errors < 0).any() or not 0 < coverage < 1 or samples < 1):
        raise ValueError("The published error band data is invalid.")
    return errors, coverage, samples


def forecast_table(prediction, calibration):
    output = prediction.rename_axis("timestamp_utc").reset_index()
    if calibration is not None:
        errors = calibration[0]
        output["lower_c"] = output["temperature_c"] - errors
        output["upper_c"] = output["temperature_c"] + errors
    return output


def draw_forecast(history, output, calibration):
    observed = history.tail(24).rename_axis("timestamp_utc").reset_index()
    plot_data = pd.concat([observed.assign(series="Observed"), output.assign(series="Forecast")])
    plot_data["utc"] = plot_data["timestamp_utc"].dt.strftime("%b %d, %H:%M UTC")
    # Use UTC on the horizontal axis even when the device has another local timezone.
    x = alt.X("timestamp_utc:T", title="Time (UTC)", scale=alt.Scale(type="utc"),
              axis=alt.Axis(tickCount=5, labelOverlap="greedy", labelFlush=False, format="%d %b %H:%M"))
    y = alt.Y("temperature_c:Q", title="Temperature (°C)", scale=alt.Scale(zero=False),
              axis=alt.Axis(tickCount=5))
    line = alt.Chart(plot_data).mark_line(strokeWidth=3).encode(
        x=x, y=y,
        color=alt.Color("series:N", legend=None,
                        scale=alt.Scale(domain=["Observed", "Forecast"], range=[OBSERVED, FORECAST])),
    )
    forecast_points = plot_data.loc[plot_data["series"].eq("Forecast")]
    tooltip = [alt.Tooltip("utc:N", title="Time"),
               alt.Tooltip("temperature_c:Q", title="Forecast °C", format=".1f")]
    layers = []
    if calibration is not None:
        layers.append(alt.Chart(output).mark_area(color=BAND, opacity=0.8).encode(
            x=x, y=alt.Y("lower_c:Q", scale=alt.Scale(zero=False), title="Temperature (°C)"),
            y2="upper_c:Q",
        ))
        tooltip.extend([alt.Tooltip("lower_c:Q", title="Lower °C", format=".1f"),
                        alt.Tooltip("upper_c:Q", title="Upper °C", format=".1f")])
    cutoff = alt.Chart(pd.DataFrame({"timestamp_utc": [history.index[-1]]})).mark_rule(
        color=MUTED, strokeDash=[4, 4], opacity=.6,
    ).encode(x=x)
    points = alt.Chart(forecast_points).mark_point(opacity=.01, size=110).encode(x=x, y=y, tooltip=tooltip)
    chart = alt.layer(*layers, cutoff, line, points).properties(height=280).configure_view(stroke=None).configure_axis(
        labelColor=MUTED, titleColor=INK, gridColor=GRID, domainColor=GRID, tickColor=GRID,
        labelFontSize=11, titleFontSize=12, labelPadding=7, titlePadding=9,
    )
    band_key = ""
    if calibration is not None:
        band_key = f'<span><i class="band" style="background:{BAND}"></i>{calibration[1]:.0%} hourly error band</span>'
    st.markdown(f'<div class="forecast-key"><span><i style="background:{OBSERVED}"></i>Observed</span>'
                f'<span><i style="background:{FORECAST}"></i>Forecast</span>{band_key}</div>', unsafe_allow_html=True)
    st.altair_chart(chart, theme=None, alt="Observed temperatures followed by the 24-hour GRU forecast.")


def about_model(is_final, epoch, calibration):
    with st.expander("About this model"):
        st.markdown(
            "**Training data.** Hourly NOAA GHCNh temperature observations from Hartford Bradley International Airport "
            "(station USW00014740), January 2023 to December 2024. The recurrent model takes 336 consecutive hourly "
            "temperatures and forecasts the next 24 on CPU."
        )
        summary_path = FINAL / "test_summary.json"
        held_out_coverage = None
        if is_final and summary_path.is_file():
            test = json.loads(summary_path.read_text(encoding="utf-8"))
            scores = test["representative_gru"]
            held_out_coverage = test.get("interval_coverage_test", {}).get("overall")
            st.markdown(f"**Held-out test.** MAE **{scores['mae_celsius']:.2f} °C** and RMSE "
                        f"**{scores['rmse_celsius']:.2f} °C** across {test['test_windows']:,} forecast windows. "
                        f"The app uses seed {test['representative_seed']}, epoch {epoch}.")
        else:
            st.markdown(f"**Checkpoint.** Development model, epoch {epoch}.")
        if calibration is not None:
            _, coverage, samples = calibration
            observed = (f" They covered {held_out_coverage:.1%} of held-out hourly readings."
                        if held_out_coverage is not None else "")
            st.markdown(
                f"**Error bands.** Each lead time uses its {coverage:.0%} absolute-error quantile from "
                f"{samples:,} validation forecasts. The shaded range describes typical error for one hour at a time. "
                f"Coverage can vary when weather patterns change.{observed}"
            )
        st.markdown(
            "**Known weakness.** The model sees past temperature only. Sudden weather changes can be hard to forecast, "
            "especially farther ahead."
        )


def main():
    st.set_page_config(page_title="Bradley Forecast", layout="wide")
    st.markdown(FORECAST_STYLES, unsafe_allow_html=True)
    st.markdown(
        '<section class="station-header"><div class="station-kicker">NOAA station USW00014740</div>'
        '<h1>Bradley Forecast</h1><p>24-hour temperature outlook for Hartford Bradley International Airport.</p></section>',
        unsafe_allow_html=True,
    )
    checkpoint, sample, is_final = artifact_paths()
    selection = st.segmented_control("Temperature history", ["Example data", "Upload CSV"], default="Example data")
    if selection == "Upload CSV":
        source = st.file_uploader("Hourly temperature readings", type=["csv"], max_upload_size=1,
                                  help="Use 336 consecutive UTC readings with timestamp_utc and temperature_c columns.")
        if sample.is_file():
            st.download_button("Download example input", sample.read_bytes(), "bradley_example.csv", "text/csv")
        if source is None:
            st.info("Upload 336 consecutive hourly readings in UTC and °C to start.")
            return
        if source.size > MAX_UPLOAD_BYTES:
            st.error("Use a CSV smaller than 1 MB.")
            return
    else:
        source = sample

    try:
        history = read_history(source)
        checksum_path = checkpoint.parent / "checkpoint.sha256"
        checksum = expected_checksum(checksum_path) if is_final and checksum_path.is_file() else None
        modified_ns = checkpoint.stat().st_mtime_ns if checkpoint.is_file() else None
        model, mean, scale, epoch = load_model(checkpoint, modified_ns, checksum)
        prediction = forecast(history, model, mean, scale)
        calibration = read_calibration(FINAL / "forecast_intervals.json") if is_final else None
    except (ValueError, OSError, RuntimeError, KeyError) as error:
        st.error(f"Unable to generate a forecast. {error}")
        return

    origin = history.index[-1].strftime("%d %b %Y at %H:%M UTC")
    st.markdown(f'<div class="forecast-header"><h2>Next 24 hours</h2><p>Readings end {origin}</p></div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="forecast-extremes">'
        f'<dl><dt>Forecast low</dt><dd>{prediction.min():.1f} °C</dd></dl>'
        f'<dl><dt>Forecast high</dt><dd>{prediction.max():.1f} °C</dd></dl></div>',
        unsafe_allow_html=True,
    )
    output = forecast_table(prediction, calibration)
    draw_forecast(history, output, calibration)
    if calibration is not None:
        st.caption(f"The {calibration[1]:.0%} bands use past validation errors for each forecast hour.")
    output["timestamp_utc"] = output["timestamp_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    st.download_button("Download hourly forecast", output.to_csv(index=False), "bradley_forecast.csv", "text/csv")
    about_model(is_final, epoch, calibration)


if __name__ == "__main__":
    main()
