# Alarm results

Canonical outputs of the **rolling-burden alarm** on **DB1**
([`scripts/03_analysis/alarm/`](../../scripts/03_analysis/alarm/)).

## Clinical clock (DB1)

Versioned clock: [`data/processed/clinical/DB1/clock_bbdd.xlsx`](../../data/processed/clinical/DB1/clock_bbdd.xlsx)  
(`fecha_inicio` / `fecha_fin` / `evento` → `t_evento = fin − inicio`).

Same snapshot as `runs/Evento_DB1_clock/paper_W3_H4/clock_used.csv`.  
`default_clock_path()` in `clock_schema.py` prefers this file (optional local fallback: `data/revision/clock_bbdd.xlsx`).

## Layout (tracked vs local)

```
results/alarm/
├── README.md
├── alarm_granularity_report.{md,html,pdf}   # granularity report (θ = 1.60)
├── analysis_figures/                        # delivery panel (tracked)
├── tables/                                  # small shared metrics tables (tracked)
├── figures/                                 # working plots — gitignored (local)
├── base_analysis/                           # lock CSVs tracked; figures/ gitignored
└── runs/Evento_DB1_clock/                   # thin delivery only (see below)
    ├── paper_W3_H4/                         # metrics + clock_used + decision_points
    ├── Bt_vs_mensual/                       # Table S4 + Youden + build_teb2.py
    └── granularity/                         # sweep summary CSVs + PROVENANCE
```

### What is versioned under `runs/`

Only slim delivery files (whitelist in `.gitignore`). Still on disk but **not** in git:
`daily_sliding_puf*`, `collapsed_puf*`, `puntos_decision*`, run figures, docx informes, `cotejo_hdo_*`, etc.

| Pack | Role |
|------|------|
| `…/Bt_vs_mensual/table_S4_tested_metrics_both_windows.csv` | Table S4 (canonical) |
| `…/Bt_vs_mensual/youden_objetivo_teb2.csv` | Frozen Youden cut on the **1013** objetivo landmarks |
| `…/paper_W3_H4/decision_points_W3_H4.csv` | Paper landmarks |
| `base_analysis/objetivo.csv` + `decision_points_collapsed.csv` | Lock for missingness / LDA (1013 / 1019) |
| [`results/missingness/`](../missingness/) | Revision sensitivity packs (DB1 / 1013) |
| `analysis_figures/` | Report panel (prefer over `figures/`) |

## Operating threshold

- Paper monthly collapsed (granularity report): **θ = 1.60** (sum of last W=3 monthly pUF).
- Frozen teb2 / missingness / ablation cut: see `youden_objetivo_teb2.csv` (N=1013 in-file) / pack PROVENANCE (≈ **1.0596** on the stored load scale).

## Regenerate

```bash
python scripts/03_analysis/alarm/run_paper_alarm.py \
  --clock data/processed/clinical/DB1/clock_bbdd.xlsx --run-id Evento_DB1_clock --theta 1.60

python scripts/03_analysis/alarm/write_granularity_report.py --run-id Evento_DB1_clock
```

Full pipeline / plots: [`scripts/03_analysis/alarm/README.md`](../../scripts/03_analysis/alarm/README.md).
