# Monthly-block + alarm stability (collapsed, digital observation time)

## Starting point (locked)
- Report: `results/alarm/frozen_lock/granularity_report.docx` (§2 Collapsed monthly)
- Landmarks: `results/alarm/frozen_lock/decision_points_collapsed.csv`
- Evaluable monthly-collapsed landmarks (see lock CSV)
- Clock: **Tiempo_obs digital** / t_evento_eb2 (labels in `target`)
- W = 3 months, H = 4 months (120 days)
- Fixed cut: **S_m = AUC_W ≥ 1.0596384140662845** (Youden on the objective lock; not re-tuned per replica)

## Method
- Freeze VQ-VAE day-types + dictionary; re-fit LDA replicates (K=6, 100 passes)
- Hungarian align topics by cosine of P(day-type|topic); **no outcomes**
- After alignment: F=T0–2, U=T3–5, pUF = P(U)
- Monthly pUF on 30-day blocks → 3-block load (`AUC_W` / `S_m`) at each lock point
- Leave-20%-out: inference on held-out patients allowed; metrics split **in_fit** vs **held_out**

## Outputs
- `design_meta.json`, `base_landmarks_1019_collapsed.csv`
- `per_replica_summary.csv`, `per_point_scores.csv`, `headline_summary.json`
- Replica LDA models may be reused from the archive paths with `--reuse-models`.
