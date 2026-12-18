# Alarm results

Canonical outputs of the **rolling-burden alarm** on **DB1**
([`scripts/03_analysis/alarm/`](../../scripts/03_analysis/alarm/)).

## Clinical clock (DB1)

Versioned clock: [`data/processed/clinical/DB1/clock_bbdd.xlsx`](../../data/processed/clinical/DB1/clock_bbdd.xlsx)  
(`fecha_inicio` / `fecha_fin` / `evento` → `t_evento = fin − inicio`).

Same snapshot as `runs/Evento_DB1_clock/paper_W3_H4/clock_used.csv`.  
`default_clock_path()` in `clock_schema.py` prefers this file (optional local fallback: `data/revision/clock_bbdd.xlsx`).

## Layout (tracked)

```
results/alarm/
├── README.md
├── alarm_granularity_report.{md,html,pdf}   # granularity report (θ = 1.60)
├── figures/ / analysis_figures/ / tables/   # shared delivery figures & small tables
├── base_analysis/                           # locked 1019-landmark pack (LDA stability)
└── runs/Evento_DB1_clock/                   # canonical DB1 clock run
    ├── paper_W3_H4/                         # manuscript W=3 / H=4 baseline
    ├── Bt_vs_mensual/                       # teb2 monthly load, Table S4, Youden
    ├── granularity/                         # W×H / cadence experiment
    └── cotejo_hdo_20261022/                 # HDO cross-check (optional)
```

### What belongs where

| Pack | Role |
|------|------|
| `runs/Evento_DB1_clock/` | **Current** alarm delivery on the DB1 clock |
| `…/Bt_vs_mensual/table_S4_tested_metrics_both_windows.csv` | Table S4 (canonical tested metrics) |
| `…/Bt_vs_mensual/youden_1016_teb2.csv` | Frozen Youden cut used by ablation / missingness |
| `base_analysis/` | Frozen landmarks for LDA stability (do not mix with Evento_DB1_clock without noting) |
| [`results/missingness/`](../missingness/) | Revision sensitivity packs on the same DB1/1013 objective (Real_coverage, Sensitivity_*, variable_ablation) |

Large regenerable series (`daily_sliding_puf`, etc.) stay under `results/alarm/_local/` (**gitignored**).  
Table S4 scan intermediates are gitignored; keep `table_S4_tested_metrics_both_windows.csv`.

## Operating threshold

- Paper monthly collapsed (granularity report): **θ = 1.60** (sum of last W=3 monthly pUF).
- Frozen teb2 / missingness / ablation cut: see `youden_1016_teb2.csv` / pack PROVENANCE (≈ **1.0596** on the stored load scale).

## Regenerate

```bash
python scripts/03_analysis/alarm/run_paper_alarm.py \
  --clock data/processed/clinical/DB1/clock_bbdd.xlsx --run-id Evento_DB1_clock --theta 1.60

python scripts/03_analysis/alarm/write_granularity_report.py --run-id Evento_DB1_clock
```

Full pipeline / plots: [`scripts/03_analysis/alarm/README.md`](../../scripts/03_analysis/alarm/README.md).
