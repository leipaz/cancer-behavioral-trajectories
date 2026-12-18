# Rolling-burden alarm (`03_analysis/alarm`)

Prospective **rolling-burden** alarm built on LDA / DCABP topic probabilities
(unfavourable topics **3 + 4 + 5** → `pUF`). Downstream of the VQ-VAE → LDA
pipeline; not a VQ-VAE training step.

## Inputs (current DB1 contract)

| Path | Role |
|------|------|
| `data/processed/clinical/DB1/clock_bbdd.xlsx` | **Canonical** clinical clock for `main_alarm` |
| `data/processed/lda/DB1/` | Monthly topics / rangos used with the DB1 clock |
| `data/daily_summaries/DB1/daily_summary_checked.csv` | Filtered daily (missingness / ablation encode) |
| `data/processed/DCABPs/topics_probs.xlsx` | Legacy master topics (pre-DB1 clock runs) |
| `data/processed/clinical/Subjects_data.xlsx` | Legacy clinical FU (`--legacy-subjects-clock`) |

## Definitions (short)

| Term | Meaning |
|------|---------|
| **pUF** | P(topic 3)+P(topic 4)+P(topic 5) |
| **Sampled / sliding** | Daily LDA on last 30 days; burden = rolling mean over **W** days |
| **Collapsed** | One LDA per non-overlapping block (7 / 14 / 30 d); own burden |
| **W** | Lookback (burden window) |
| **H** | Horizon for PD label after the decision |

Operating point used here: **monthly collapsed**, W ≈ 3 months, H ≈ 4 months, θ ≈ 1.61 (sum scale).

## Quick start

```bash
# Prefer: orchestrated pipeline (reuse existing pUF tables)
.venv/bin/python scripts/03_analysis/alarm/run_alarm_pipeline.py --skip-lda

# Manuscript monthly replication only
.venv/bin/python scripts/03_analysis/alarm/run_alarm_pipeline.py --monthly-only

# Rebuild collapsed pUF then sweep
.venv/bin/python scripts/03_analysis/alarm/run_alarm_pipeline.py --rebuild-collapsed --skip-lda

# Also write example patient trajectories
.venv/bin/python scripts/03_analysis/alarm/run_alarm_pipeline.py --skip-lda --with-trajectories
```

## Scripts

| Script | Role |
|--------|------|
| `run_alarm_pipeline.py` | Orchestrator (monthly → sweep → missingness → optional plots) |
| `rolling_burden_alarm.py` | Core monthly metrics / clinical paths |
| `sliding_burden_alarm.py` | Sampled + collapsed decision points |
| `build_daily_sliding_puf.py` | Build daily sliding pUF (LDA windows) |
| `build_collapsed_puf.py` | Build collapsed weekly / biweekly pUF |
| `run_granularity_sweep.py` | Granularity × (W, H) sweep + monthly replication |
| `analyze_missingness_and_wh_grid.py` | Funnel + AUC heatmaps vs W/H |
| `plot_patient_trajectories.py` | Paper-style trajectories |
| `plot_granularity_trajectories.py` | Sampled vs collapsed trajectories |
| `plot_analysis_figures.py` | High-res summary (Obs_time + AUROC patient-bootstrap CIs) + simplified trajectories |

## Outputs

All under `results/alarm/`:

| Path | Content |
|------|---------|
| `main_alarm/tables/` | Shared metrics tables |
| `main_alarm/paper_W3_H4/` | Paper landmarks + metrics |
| `main_alarm/granularity/` | W×H sweep CSVs |
| `main_alarm/monthly_teb2/` | Table S4 + Youden |
| `main_alarm/report/` | Granularity report (md/html) + delivery figures |
| `frozen_lock/` | Shared 1013/1019 lock CSVs |
| `figures/` | Working plots (local / gitignored) |

See also [`results/alarm/README.md`](../../../results/alarm/README.md) and notebooks under
[`notebooks/revision_experiments/`](../../../notebooks/revision_experiments/).
