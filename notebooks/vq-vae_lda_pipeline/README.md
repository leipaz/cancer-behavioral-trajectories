# VQ-VAE → LDA pipeline

Example end-to-end notebooks (**daily → VQ-VAE profiles → LDA / DCABPs**). Same method for every clinical DB — point inputs at the matching `data/daily_summaries/DB*/` and `data/processed/clinical/DB*/`.

| Step | Notebook | Role |
|------|----------|------|
| 1 | `daily_to_profiles.ipynb` | VQ-VAE → day-type profiles |
| 2 | `profiles_pkl_to_csv.ipynb` | Profiles → user embeddings |
| 3 | `profiles_to_dcabp.ipynb` | LDA topics + clinical merge |
| 4 | `profile_decodification.ipynb` | Decode top day-types per topic |
| 5 | `lda_dcabp_evolution.ipynb` | DCABP evolution over time |

Data layout: [`data/README.md`](../../data/README.md). Scripts: [`scripts/README.md`](../../scripts/README.md). Environment: repo-root `.venv` + `requirements.txt`.
