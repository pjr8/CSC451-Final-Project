# Fresh archive evaluation protocol

Freeze the selected seed 11 GRU checkpoint and training selection record before retrieving 2026 data. The post-training collection draws solely from NOAA GHCNh station USW00014740. Use archived observations from June 1 through December 1, 2026, to construct complete 336-hour input and 24-hour target windows. Assess the first 30 eligible daily forecast origins at 00:00 UTC between July 1 and November 30, 2026. Eligibility depends on complete hourly coverage under the frozen quality policy. The 24-hour target blocks do not overlap. The preceding input histories can overlap.

Use the saved model without refitting or tuning. Compare the aggregate MAE and RMSE against the frozen seed 11 GRU on the 2025 test split. Also report persistence and the prior-day curve over the same fresh archive cases. The results describe retrospective forecasts on data retrieved after training. All verifying weather observations happened before the run.

```shell
python fresh_evaluation.py freeze
python fresh_evaluation.py score
```

The receipt hashes the trained checkpoint and selection file before retrieval. The scoring script verifies both hashes before processing the archive. It records collection time, URL, SHA-256, and cleaning counts. Repeating the score command uses the saved archive excerpt. A repeat keeps the original collection time.
