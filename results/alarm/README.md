# Alarm results

Rolling-burden alarm on **DB1** ([`scripts/03_analysis/alarm/`](../../scripts/03_analysis/alarm/)).

Clinical clock: [`data/processed/clinical/DB1/clock_bbdd.xlsx`](../../data/processed/clinical/DB1/clock_bbdd.xlsx).

```
results/alarm/
├── frozen_lock/              # shared lock CSVs (missingness / ablations)
├── main_alarm/
│   ├── paper_W3_H4/          # paper metrics + clock_used + decision_points
│   ├── monthly_teb2/         # Table S4 + Youden
│   ├── granularity/          # W×H sweep + PROVENANCE
│   ├── report/               # granularity report + delivery figures
│   └── tables/
└── figures/                  # working plots
```

| Pack | Role |
|------|------|
| `main_alarm/paper_W3_H4/` | Paper landmarks + metrics |
| `main_alarm/monthly_teb2/` | Table S4 + Youden cut |
| `frozen_lock/` | Lock for missingness / LDA stability |
| [`../missingness/`](../missingness/) | Sensitivity / coverage / ablation |

Scripts and definitions: [`scripts/03_analysis/alarm/README.md`](../../scripts/03_analysis/alarm/README.md).
