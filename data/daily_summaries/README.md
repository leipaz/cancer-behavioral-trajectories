# Daily summaries

## Current canonical inputs (final)

Only the **filtered daily** for each clinical DB belongs here (plus DB2’s extended
daily when topics are anchored on study start). Topic / LDA outputs live under
[`../processed/lda/DB1|DB2|DB3/`](../processed/lda/).

| Path | Source dates | Role |
|------|----------------|------|
| [`DB1/daily_summary_checked.csv`](DB1/daily_summary_checked.csv) | DB1 Oct 2 2026 | Daily filtered to DB1 window |
| [`DB2/daily_summary_checked.csv`](DB2/daily_summary_checked.csv) | DB2 Oct 2 2026 | Daily filtered to DB2 window |
| [`DB2/daily_summary_from_study_start_to_fin_DB2.csv`](DB2/daily_summary_from_study_start_to_fin_DB2.csv) | study start → Fin_datos_DB2 | **Extended** (DB1∪DB2) when topics are anchored on inicio |
| [`DB3/daily_summary_checked.csv`](DB3/daily_summary_checked.csv) | DB3 Oct 2 2026 | Daily filtered to DB3 window |

Clinical date tables: [`../processed/clinical/DB1|DB2|DB3/`](../processed/clinical/).

### How to extract topics from a DB

Same pipeline for every DB (see [`notebooks/vq-vae_lda_pipeline/`](../../notebooks/vq-vae_lda_pipeline/)
or `scripts/03_analysis/lda/`):

1. Point step 1 at the chosen `DB*/daily_summary_checked.csv` (or the DB2 extended daily if required).
2. Run VQ-VAE → profiles → user embeddings.
3. Apply LDA / monthly topics → write under `data/processed/lda/<DB>/`.
4. Merge clinical columns from the **same** DB’s `fechas_cnio_*.xlsx`.

### What does **not** belong in `DB*/`

- Topic tables, audits, rangos → `data/processed/lda/DB*/`
- Densified VQ-VAE model inputs → `data/processed/vq-vae/DB*/`
- QC checks (daily vs CNIO dates, duplicates) → local `results/by_db/DB*/` (not versioned)

## Legacy (root of this folder)

Older single-window files (`daily_datesdb1*.csv`, `oncology_*`, zips). Prefer `DB1/` / `DB2/` / `DB3/` for new work.
