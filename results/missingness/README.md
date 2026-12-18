# Missingness / coverage results (thin delivery)

Sensitivity packs for the **DB1 / 1013** frozen alarm lock
([`results/alarm/frozen_lock/`](../alarm/frozen_lock/), Youden from
[`results/alarm/main_alarm/monthly_teb2/`](../alarm/main_alarm/monthly_teb2/)).

```
results/missingness/
├── DAILY_VQVAE_PROCEDURE.md
├── Sensitivity_to_artificial_missingness/   # artificial gap ramp + figures + report
├── Real_coverage/                           # observed coverage bands + comparator
└── variable_ablation/                       # drop/keep variable scenarios + stepwise
```

## Versioned vs local

**Tracked (~100 files):** reports (md/docx), PROVENANCE, summary/metrics CSVs,
delivery figures, ablation scenario landmarks + `performance_by_scenario.csv`.

**Local only (gitignore):**
- `ramp_db1_175_sport_*/` — full seed/ramp reruns that feed the Sensitivity pack
- `variable_ablation/audit/`, `variable_ablation/stepwise/landmarks/`
- `gaps_3_7_14/`, `procedure_check/`

Scripts: [`scripts/03_analysis/alarm/`](../../scripts/03_analysis/alarm/)
(`run_missingness_*`, `run_coverage_*`, `run_variable_ablation*`, `build_punto*_informe.py`).
