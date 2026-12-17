# VQ-VAE → LDA pipeline (notebooks)

Run these notebooks **in order** from the repository root (or with this folder as the Jupyter working directory).

These notebooks are the **example** end-to-end method (daily → VQ-VAE profiles → LDA topics /
DCABPs). That procedure is the final one used for each clinical DB window; for current work,
point the daily input at the matching checked file under
[`data/daily_summaries/DB1|DB2|DB3/`](../../data/daily_summaries/) (and the matching clinical
dates under `data/processed/clinical/DB*/`). Only the DB changes — not the extraction steps.
See [`data/README.md`](../../data/README.md) and [`data/daily_summaries/README.md`](../../data/daily_summaries/README.md).

| Step | Notebook | Description |
|------|----------|-------------|
| 1 | `daily_to_profiles.ipynb` | VQ-VAE inference on daily summaries → `data/output_vq_vae/profiles_per_sample_oncology.pkl` |
| 2 | `profiles_pkl_to_csv.ipynb` | PKL → `data/processed/lda/user_embeddings_from_pkl.csv` |
| 3 | `profiles_to_dcabp.ipynb` | LDA model, topic plots, clinical merge, PD vs no-PD figures |
| 4 | `profile_decodification.ipynb` | Decode top-10 day-types per topic to behavioral features |
| 5 | `lda_dcabp_evolution.ipynb` | Monthly / daily DCABP evolution heatmaps and per-patient figures |

**Environment:** create a virtualenv, activate it, and run `pip install -r requirements.txt` from the repository root (see main [`README.md`](../../README.md)).

Scripts equivalent to several steps live under `scripts/` — see [`scripts/README.md`](../../scripts/README.md).
