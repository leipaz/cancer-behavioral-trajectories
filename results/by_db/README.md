# Results by clinical DB window (QC / densify logs)

QC of filtered dailys against CNIO dates, densify summaries, and VQ-VAE run logs.
**LDA / topic tables** live under [`data/processed/lda/DB1|DB2|DB3/`](../../data/processed/lda/),
not here.

```
results/by_db/
├── DB1/          # check_*, ventana_cnio_* …
├── DB2/
└── DB3/
```

Alarm runs: `results/alarm/<run_id>/` (e.g. `main_alarm`).
Topics method (same for every DB): [`data/daily_summaries/README.md`](../../data/daily_summaries/README.md).
