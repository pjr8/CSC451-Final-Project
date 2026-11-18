# November 18 progress evidence

The GRU uses 336 observed hourly temperatures at Hartford Bradley to predict all 24 hours of the following day. The run used 15,306 training windows and stopped after 8 epochs on an RTX 3070 Ti. Epoch 3 had the lowest validation MAE, so the run saved that checkpoint. See `sequence_report.json` for settings, timings, and per-epoch metrics.

## Validation comparison

All methods score the same 3,371 validation windows and 24 forecast hours per window. Temperature is a regression target, so MAE and RMSE in °C replace largest-class accuracy.

| Model | MAE (°C) | RMSE (°C) |
| --- | ---: | ---: |
| Persistence | 4.35 | 5.65 |
| Repeat prior day | 3.82 | 4.88 |
| Ridge regression | 2.74 | 3.65 |
| GRU (epoch 3) | 2.79 | 3.73 |

Validation MAE rose from 2.79°C at epoch 3 to 3.31°C at epoch 8 while training error fell. The selected checkpoint's MAE also rose from 1.11°C at hour +1 to 3.54°C at hour +24.

- **Persistence** repeats the last observed temperature at every lead.
- **Repeat prior day** uses the matching hour from the preceding 24 hours.
- **Ridge regression** uses the same 336 lagged values as the GRU and produces 24 outputs. Its scaler and coefficients are fitted on training windows only with fixed regularization strength α = 1.0.
- **GRU** uses the training-only scaler and the selected checkpoint.

`validation_metrics.csv` gives each aggregate score. `validation_by_lead.csv` reports errors by forecast hour. `gru_learning_curve.csv` records training RMSE and validation MAE by epoch. Training RMSE uses predictions made as the weights update during each epoch. `experiments.csv` records all four progress comparisons and their `RUN_NOTE` values.

The split audit includes test window counts. Test scoring remains reserved for the final evaluation. The validation example is the first complete validation forecast origin in chronological order. It pairs a 336-row app input with 24 later observations and saved forecasts.

## Reproduction

From the repo root, with the project requirements installed and a CUDA GPU available:

```shell
python sequence_pilot.py --require-gpu --fraction 1 --epochs 10 --planned-epochs 30 --output-dir outputs/progress_2026-11-18
python progress_benchmark.py --training-dir outputs/progress_2026-11-18 --output-dir results/progress_2026-11-18
```

`progress_benchmark.py` constructs training and validation windows for fitting and scoring. Its checkpoint evaluation uses PyTorch's `weights_only=True` loader.
