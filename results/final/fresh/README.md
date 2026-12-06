# Fresh archive forecast evaluation

The seed 11 GRU was frozen on December 6, 2026, at 17:32:17 UTC. We retrieved new NOAA observations after the freeze and used the model as saved. The 30 forecast origins run from July 1 through August 21, 2026. Each starts at 00:00 UTC, with 720 distinct verifying hours through August 22. This is a retrospective forecast exercise using newly collected archive data. The weather itself occurred before the model freeze.

| Model | MAE (°C) | RMSE (°C) |
| --- | ---: | ---: |
| GRU, seed 11 | 1.99 | 2.66 |
| Repeat prior day | 2.49 | 3.21 |
| Persistence | 3.73 | 4.46 |

The same GRU scored 2.36°C MAE and 3.14°C RMSE on the 2,528-window 2025 held-out set. Fresh MAE was 0.37°C lower. The archive sample covers 30 summer days in 2026 and takes one forecast per day. The held-out set includes an hourly range of origins from July through December 2025. Season, sample size, selection cadence, and archive format can affect the comparison. The 24-hour target ranges do not overlap within the fresh set. Input histories can overlap.

## Provenance and replay

The [first 2026 GHCNh retrieval](initial_ghcnh_check.json) supplied zero eligible cases under the frozen legacy quality-code policy. We used the documented [LCDv2 source amendment](../../../data/FRESH_PROTOCOL_AMENDMENT.md) before scoring. Of 6,115 archived LCDv2 rows in the source excerpt, 812 lacked a usable numeric observation, 658 were outside the METAR/SPECI scope, and 4 conflicted with their raw report timestamps. The 4,641 remaining rows matched the KBDL observation in time and Celsius temperature. There were zero duplicate station/timestamp rows after filtering.

[Report and timestamps](report.json) · [Model freeze](freeze.json) · [LCDv2 source and checksum](lcdv2_source.json) · [30 forecast cases](cases.csv) · [720 observed values and predictions](predictions.csv)

From the repository root, run `python fresh_evaluation.py score` to verify checksums and replay the saved data excerpts. This command scores the 2026 archive sample using the saved model. It does not reopen the 2025 test split.
