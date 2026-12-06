# Bradley Temperature Forecast

CSC 451 final project · Paul Robinson, Shahzaib Raza, and Redwan Ahmed

**[Open the live Streamlit app](https://bradley-temperature-forecast-716827939622.us-central1.run.app)** · **[Download the model weights](https://github.com/pjr8/CSC451-Final-Project/releases/tag/final-2026-12-07)**

A student can upload two weeks of hourly temperatures from Hartford Bradley International Airport and see the next 24 hourly predictions, expected high and low, and historical error bands. The app includes a validation example for the live demo.

The selected GRU averaged **2.401°C MAE** across three seeds on the held-out test split, 0.026°C higher than the strongest baseline, Ridge regression (2.376°C). The preselected seed 11 checkpoint in the app scored **2.357°C MAE**.

## Data and leakage checks

We downloaded 40,052 raw 2023–2025 observations from NOAA’s Global Historical Climatology Network hourly archive for station `USW00014740` on November 4, 2026. The [20 original rows](data/raw_samples_20.psv), [source manifest](data/raw/manifest.json), and [cleaning rules](data/README.md) document the original source and CC0-1.0 license.

The pipeline removed 2 invalid rows, 125 rows based on source or quality flags, and 0 duplicate timestamps. It retained 39,925 rows. The last valid reading in each hour defines the hourly temperature. Missing hours stay missing, so we discard windows that lack any required hour.

| Split | Dates (UTC) | Complete windows |
| --- | --- | --- |
| Training | Jan 2, 2023 to Dec 29, 2024 | 15,306 |
| Validation | Dec 30, 2024 to Jun 29, 2025 | 3,371 |
| Held-out test | Jun 30 to Dec 28, 2025 | 2,528 |

Each window uses 336 prior hourly temperatures as input and the next 24 NOAA readings as targets. We split by complete weeks before constructing windows, keep each window inside one split, and fit scaling on training data only. The same station appears in all three splits with disjoint time ranges. The independent [100-window audit](results/final/label_audit.json) matched every reading and target against raw records. This regression dataset has no classes, manual labels, or human subjects.

## Model and training

The GRU reads temperatures in time order and carries information across hours. Its 3 recurrent layers use 256 hidden units each. A 32-unit head produces all 24 temperatures together. The selected model has **997,432 trainable parameters**. Input shape is `[batch, 336, 1]` and output shape is `[batch, 24]`. At inference, the app converts predicted values back to Celsius.

Selected settings: **Adam**, learning rate **0.0003**, batch size **32**, dropout **0.1** in the head, gradient clipping at 1.0, and mean squared error loss. We trained for up to 8 epochs and stopped after 4 without better validation MAE. Hardware: **NVIDIA GeForce RTX 3070 Ti**. Python 3.12.16, PyTorch 2.11.0+cu128, NumPy 2.3.5, pandas 3.0.1. See the [original pilot timing and T4 capacity attempts](results/sequence/README.md).

The logged sweep and three refits used **20.77 minutes** for training and validation. This total includes the recorded divergent run and excludes startup, preparation, and its first interrupted attempt.

## Experiment log

Each row changes one setting relative to E01, with seed 11 and the same split. The six runs varied learning rate, optimizer, model width, and dropout. Training minutes exclude validation and preparation.

| Run | Change | Settings¹ | Best val. MAE (°C) | Best epoch / run | Train (min) |
| --- | --- | --- | --- | --- | --- |
| E01 | Reference GRU | Adam; LR 0.001; 256 units; p=0.1 | 2.787 | 3 / 7 | 2.45 |
| E02 | Learning rate 0.0003 | Adam; LR 0.0003; 256 units; p=0.1 | 2.753 | 7 / 8 | 2.43 |
| E03 | Learning rate 0.003 | Adam; LR 0.003; 256 units; p=0.1 | 3.001 | 2 / 4 | 1.67 |
| E04 | SGD with momentum 0.9 | SGD with momentum; LR 0.001; 256 units; p=0.1 | 4.257 | 8 / 8 | 2.48 |
| E05 | 128 hidden units | Adam; LR 0.001; 128 units; p=0.1 | 2.795 | 4 / 8 | 0.24 |
| E06 | Output dropout 0.3 | Adam; LR 0.001; 256 units; p=0.3 | 2.918 | 2 / 6 | 1.84 |

¹ All runs use batch size 32 and three recurrent layers. The [experiment CSV](results/final/experiments.csv) records the complete settings and stop reasons. Non-finite loss disqualified E03 at epoch 5. Its best score and epoch count reflect the finite epochs.

We chose **E02** (Learning rate 0.0003) at **2.753°C validation MAE**, a **0.034°C** improvement over the reference. Its best checkpoint was epoch 7 of 8. We froze the configuration, trained seeds 11, 22, and 33, and scored all frozen runs together in one [test evaluation](results/final/test_evaluation.json). The app serves seed 11, designated before test scoring.

The 128-unit run reached 2.795°C validation MAE with 253,368 parameters. It trained in 14.6 seconds, compared with 147.3 seconds for the reference. It offers a lower-compute option for a future run.

For the representative seed, training loss kept falling overall after epoch 7, while validation loss rose by 1.05°C² to 14.60°C². This divergence suggests overfitting. We use the checkpoint with lowest validation MAE.

![Training and validation loss by epoch](results/final/learning_curves.png)

## Held-out results

MAE measures average absolute error. RMSE gives larger misses more weight. Both are reported in °C across 60,672 hourly predictions per model. A confusion matrix applies to classification. This project predicts continuous temperatures.

| Model | MAE (°C) | RMSE (°C) | GRU train time (min) |
| --- | --- | --- | --- |
| Persistence | 4.090 | 5.267 | — |
| Repeat prior day | 3.303 | 4.343 | — |
| Ridge regression | 2.376 | 3.208 | — |
| Small MLP | 2.498 | 3.337 | — |
| GRU seed 11 | 2.357 | 3.135 | 2.47 |
| GRU seed 22 | 2.458 | 3.250 | 2.57 |
| GRU seed 33 | 2.389 | 3.192 | 2.67 |
| **GRU mean ± sample SD** | **2.401 ± 0.051** | **3.193 ± 0.057** | — |

Persistence repeats the latest value. Repeat prior day uses the preceding 24-hour curve. Ridge fits a linear mapping with α = 1. The small MLP maps 336 inputs through one 64-unit hidden layer to 24 outputs. Its best validation MAE was 2.930°C. All methods predict the same targets.

![Test MAE by forecast lead](results/final/test_error_by_lead.png)

## What went wrong

For the seed 11 model, test MAE increased from **0.91°C at +1 hour** to **2.91°C at +24 hours**. Among 12 large-error windows with separate target ranges, 10 ran warm, 2 ran cold, and 11 understated the observed daily temperature swing. These cases are selected for large errors and describe failure modes rather than typical forecasts.

The highest-error window began at 2025-12-25T18:00:00+00:00. At hour +21, the model predicted 5.6°C and the recorded value was -8.3°C. The app uses one station’s temperature history. Weather fronts and other abrupt changes are hard to anticipate from that input alone.

![Observed and predicted temperatures in the highest-error test window](results/final/largest_error_forecast.png)

[Review all 12 error examples](results/final/error_examples.csv) and the [complete by-lead results](results/final/test_by_lead.csv).

## Fresh data collected after model freeze

The initial GHCNh download yielded zero eligible windows under the original filter. Its 2026 source codes carried blank legacy quality flags. We retained that outcome and used NOAA Local Climatological Data v2 from the same station, checking hourly dry-bulb temperatures and timestamps against the original KBDL weather reports. The frozen model and calendar selection rule stayed fixed. [Protocol amendment](data/FRESH_PROTOCOL_AMENDMENT.md).

We retrieved previously unused 2026 NOAA data after freezing the model and scored the first 30 eligible daily origins in the predefined calendar. The selected origins span 2026-07-01 through 2026-08-21 UTC and their 24-hour targets do not overlap. These are retrospective forecasts from a new archive download. The weather observations had already occurred.

| Forecast | Fresh MAE (°C) | Fresh RMSE (°C) |
| --- | --- | --- |
| GRU seed 11 | 1.989 | 2.656 |
| Persistence | 3.729 | 4.459 |
| Repeat prior day | 2.488 | 3.215 |

The GRU’s fresh MAE was 0.37°C lower than its 2.36°C 2025 test MAE. The fresh sample uses one daily origin and a much shorter calendar period, so the difference can reflect season, origin time, or sample composition. [Protocol](data/FRESH_PROTOCOL.md) · [Fresh collection and results](results/final/fresh/report.json).

## Run the app

Open the [deployed app](https://bradley-temperature-forecast-716827939622.us-central1.run.app) and choose the included example to see a forecast. For uploads use `timestamp_utc,temperature_c` and exactly 336 unique, consecutive UTC hour timestamps, oldest first. Download the 24 predictions and error bands as a CSV.

![The Bradley Forecast app showing the next 24 hours and the hourly error band](results/final/demo-preview.png)

The app caches the GRU on CPU and loads a local checkpoint or downloads checksum-verified weights from the GitHub Release. It shows approximate 90% **pointwise** bands built from 3,371 validation windows. On the held-out test split, 93.7% of individual targets fell inside the band. Coverage can shift with weather patterns, and the figure does not give the chance that all 24 predictions land within their bands.

With Python 3.12 on Windows, run these from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.fileWatcherType none
```

On macOS or Linux, use `python3.12 -m venv .venv` and `.venv/bin/python` in place of the Windows executable. The [Docker fallback](DEPLOYMENT.md#local-docker-fallback) uses the packaged checkpoint.

## Reproduce the work

Use Python 3.12. The recorded GPU runs used CUDA 12.8. For GPU training, install the matching PyTorch CUDA wheel in place of the CPU wheel. Use a new output directory for reproductions, separate from the submitted evaluation.

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-app.txt
python data/download_data.py
python progress_splits.py
python label_audit.py
python final_training.py --output-dir outputs/reproduction --runs-dir outputs/reproduction_runs
python final_evaluate.py fit-baseline --output-dir outputs/reproduction
python final_evaluate.py score --output-dir outputs/reproduction
python -m unittest discover -s tests -v
python -m unittest discover -s tests_app -v
```

See the [fresh archive protocol](data/FRESH_PROTOCOL.md) for separate data collection. Installation for plots and Docker deployment is documented in [Deployment and demo](DEPLOYMENT.md). Earlier milestones remain in [proposal pilot](results/sequence/README.md) and [November 18 progress](results/progress_2026-11-18/README.md).

## Team contributions and AI use

The final submission includes the team’s forecasting pipeline, model results, demo app, and presentation. The proposal assigned these areas of responsibility:

| Teammate | Project responsibility |
| --- | --- |
| Paul Robinson | Model training and experiments |
| Shahzaib Raza | Data collection, cleaning, and documentation |
| Redwan Ahmed | Evaluation and Streamlit app |

Codex assisted with implementation, model experiments, checking dataset and evaluation outputs, Streamlit design, deployment, packaging, and presentation preparation. OpenAI ImageGen created the PowerPoint cover illustration. Forecasts, figures, and scores use the executed runs and evidence files linked above.
