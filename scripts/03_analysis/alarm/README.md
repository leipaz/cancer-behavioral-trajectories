# Rolling-burden alarm

Prospective alarm on LDA / DCABP topic probabilities (unfavourable topics **3+4+5** → `pUF`). Downstream of VQ-VAE → LDA; not a VQ-VAE training step.

| Input | Role |
|-------|------|
| `data/processed/clinical/DB1/clock_bbdd.xlsx` | Canonical clinical clock |
| `data/processed/lda/DB1/` | Monthly topics / rangos |
| `data/daily_summaries/DB1/daily_summary_checked.csv` | Filtered daily (missingness / ablation) |

| Term | Meaning |
|------|---------|
| **pUF** | P(topic 3)+P(topic 4)+P(topic 5) |
| **Collapsed** | One LDA per non-overlapping block (7 / 14 / 30 d) |
| **W / H** | Burden lookback / PD horizon after the decision |

Main operating point: **monthly collapsed**, W≈3 months, H≈4 months. Thresholds and locks live under [`results/alarm/`](../../../results/alarm/).

Orchestrator: `run_alarm_pipeline.py` (monthly → sweep → missingness → optional plots). Other scripts in this folder rebuild pUF tables, run the W×H sweep, or plot trajectories.

Outputs: [`results/alarm/`](../../../results/alarm/) (`main_alarm/`, `frozen_lock/`).  
Related notebooks: [`notebooks/revision_experiments/`](../../../notebooks/revision_experiments/).
