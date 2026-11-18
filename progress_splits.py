"""Export and audit the chronological splits for the progress presentation."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import pandas as pd

from pilot import ROOT, SPLITS, STATION, read_data
from sequence_pilot import FORECAST_HOURS, HISTORY_HOURS, make_sequences

DEFAULT_DIR = ROOT / 'results' / 'progress_2026-11-18'
ONE_HOUR = pd.Timedelta(hours=1)


def export_splits(output_dir: Path) -> dict:
    observations, cleaning = read_data()
    if observations.duplicated(['STATION', 'DATE']).any():
        raise ValueError('Duplicate station/timestamp keys remain after cleaning.')

    frames = []
    split_details = {}
    for split, (start, stop) in SPLITS.items():
        utc_start, utc_stop = pd.Timestamp(start, tz='UTC'), pd.Timestamp(stop, tz='UTC')
        _, _, origins = make_sequences(observations, start, stop)
        manifest = pd.DataFrame({
            'split': split,
            'station_id': STATION,
            'forecast_origin_utc': origins,
            'input_start_utc': origins - (HISTORY_HOURS - 1) * ONE_HOUR,
            'input_end_utc': origins,
            'target_start_utc': origins + ONE_HOUR,
            'target_end_utc': origins + FORECAST_HOURS * ONE_HOUR,
        })
        if manifest.empty or not origins.is_unique:
            raise ValueError(f'{split}: expected nonempty, unique forecast origins.')
        if manifest.input_start_utc.min() <= utc_start or manifest.target_end_utc.max() >= utc_stop:
            raise ValueError(f'{split}: a forecast window crosses the split boundary.')

        expected_hours = pd.date_range(utc_start + ONE_HOUR, utc_stop, freq='h', inclusive='left')
        in_split = observations.DATE.ge(utc_start) & observations.DATE.lt(utc_stop)
        observed_hours = pd.DatetimeIndex(observations.loc[in_split, 'DATE'].dt.ceil('h').unique())
        width = HISTORY_HOURS + FORECAST_HOURS
        missing = ~expected_hours.isin(observed_hours)
        missing_per_window = pd.Series(missing).rolling(width).sum().iloc[width - 1:]
        expected_origins = expected_hours[HISTORY_HOURS - 1:len(expected_hours) - FORECAST_HOURS]
        complete_origins = expected_origins[missing_per_window.eq(0).to_numpy()]
        if not origins.equals(complete_origins):
            raise ValueError(f'{split}: exported origins differ from the hourly coverage audit.')
        split_details[split] = {
            'start_utc_inclusive': utc_start.isoformat(),
            'end_utc_exclusive': utc_stop.isoformat(),
            'examples': len(manifest),
            'missing_hourly_bins': int(missing.sum()),
            'windows_rejected_for_missing_hours': int(missing_per_window.gt(0).sum()),
            'first_input_hour_utc': manifest.input_start_utc.min().isoformat(),
            'last_target_hour_utc': manifest.target_end_utc.max().isoformat(),
        }
        frames.append(manifest)

    for earlier, later in combinations(frames, 2):
        if earlier.target_end_utc.max() >= later.input_start_utc.min():
            raise ValueError('Forecast windows share time across splits.')

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(frames, ignore_index=True).to_csv(
        output_dir / 'splits.csv', date_format='%Y-%m-%dT%H:%M:%SZ', index=False,
    )
    audit = {
        'station_id': STATION,
        'task': 'Temperature regression in degrees Celsius',
        'input_hours': HISTORY_HOURS,
        'target_hours': FORECAST_HOURS,
        'cleaning': cleaning,
        'splits': split_details,
        'leakage_checks': {
            'duplicate_policy': 'Keep the last valid row per station and timestamp.',
            'duplicate_keys_remaining': 0,
            'subject_overlap': 'One station in all splits. All input and target times are disjoint across splits.',
            'before_split': 'Fixed quality filters, timestamp parsing and duplicate removal.',
            'after_split': 'Aggregate hourly bins separately and build complete windows inside each split.',
            'fitted_transforms': 'Fit scaling and all models on training rows only.',
            'test_evaluated': False,
        },
    }
    (output_dir / 'split_audit.json').write_text(json.dumps(audit, indent=2) + '\n', encoding='utf-8')
    return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    print(json.dumps(export_splits(args.output_dir), indent=2))
