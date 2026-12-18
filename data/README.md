# Data

Study datasets for this repository. The **VQ-VAE → LDA** pipeline ([`notebooks/vq-vae_lda_pipeline/`](../notebooks/vq-vae_lda_pipeline/)) uses the folders marked below; other paths are additional processed study data.

## Layout

```
data/
├── daily_summaries/              # pipeline
├── output_vq_vae/                # pipeline
├── processed/
│   ├── clinical/                 # pipeline
│   ├── lda/                      # pipeline
│   ├── DCABPs/
│   ├── DNA/
│   ├── RNA/
│   ├── data_completeness/
│   ├── liquid_biopsy/
│   └── wearables_by_period/
└── references/
    ├── genesets/
    └── xCell/
```

---


## DB windows (DB1 / DB2 / DB3) — current canonical inputs

Keep **dailys** and **clinic dates** in separate trees, one folder per DB.
These three checked dailys are the **final** inputs for encoding and topic extraction
(not the older single-file dailys at the root of `daily_summaries/`).

| Kind | Path |
|------|------|
| Daily (filtered) | `daily_summaries/DB1\|DB2\|DB3/daily_summary_checked.csv` |
| Clinic dates (original) | `processed/clinical/DB1\|DB2\|DB3/fechas_cnio_oct_2_2026.xlsx` |
| LDA / topics (per DB) | `processed/lda/DB1\|DB2\|DB3/` |
| QC of dailys vs dates | `results/by_db/DB1\|DB2\|DB3/` |
| Main alarm | `results/alarm/main_alarm/` (+ `frozen_lock/`)| `results/alarm/runs/<run_id>/` |

### Topic extraction (same method; only the DB changes)

The **procedure** to go from a daily table to LDA topics (DCABPs) is unchanged:

1. Daily behavioral summary → VQ-VAE day-type profiles  
2. Profiles → user embedding sequences  
3. LDA topics / monthly DCABPs (+ clinical merge as needed)

What changes per analysis case is **which DB daily and which clinical dates** you point that
pipeline at (`DB1`, `DB2`, or `DB3`). Do not mix a DB’s daily with another DB’s date table.

Example notebooks under [`notebooks/vq-vae_lda_pipeline/`](../notebooks/vq-vae_lda_pipeline/)
still illustrate the same steps; for DB-scoped work, set the daily input to the matching
`daily_summaries/DB*/daily_summary_checked.csv` (and the matching `processed/clinical/DB*/`
dates). Detail: [`daily_summaries/README.md`](daily_summaries/README.md).

## Pipeline data (detail)

### `daily_summaries/`

**Canonical (prefer):** `DB1/`, `DB2/`, `DB3/` — one checked daily per clinical window
(see [`daily_summaries/README.md`](daily_summaries/README.md)).

**Legacy (root of this folder; example / older single-window runs):**

| File | Description |
|------|-------------|
| `oncology_patient_ids.csv` | Cohort list: one column `user` (anonymized patient ID). |
| `oncology_patient_ids.txt` | Same IDs, one per line. |
| `oncology_daily_summary_raw.csv` | Full daily table: wearable / app / sleep / location / audio / circadian columns per `user` and `date_time`. |
| `oncology_daily_summary_model_input.csv` | **VQ-VAE input**: model feature subset plus `user`, `date_time`, `service`. |

**Notebook:** step 1 — [`daily_to_profiles.ipynb`](../notebooks/vq-vae_lda_pipeline/daily_to_profiles.ipynb)
(example paths; swap in `DB*/daily_summary_checked.csv` for the current DB-window workflow).

### `processed/clinical/`

| File | Description |
|------|-------------|
| `Subjects_data.xlsx` | Per-patient clinical table (`id`, `Date_start_HDM`, `PD_event`, `Obs_time`, …). |
| `master_table_monthly_topics.xlsx` | Monthly topic probabilities + clinical columns (master table). |
| `obs_vs_teb2_start_dates.csv` | HDM vs eB2 start dates and Obs_time vs `t_evento_eb2`. |
| `date_comparison_subjects_vs_maestra.csv` | Subjects vs master table date check. |

**Notebook:** step 3 — [`profiles_to_dcabp.ipynb`](../notebooks/vq-vae_lda_pipeline/profiles_to_dcabp.ipynb).

### `processed/lda/`

**Canonical (per DB):** `DB1/`, `DB2/`, `DB3/` — monthly / block topic tables from the shared
extraction method. See [`processed/lda/README.md`](processed/lda/README.md).

| File | Description |
|------|-------------|
| `DB1/user_embeddings.csv` | **Canonical** DB1 embeddings (`user_id`, `embedding_ids`; VQ-VAE a0, window 30). Used by stability / VAL-2. |
| `user_embeddings_from_pkl.csv` | Legacy alias kept in sync with `DB1/user_embeddings.csv`. |
| `PD_cutoff_dic_2025s_eB2_Topics_a0_6topics100000.csv` | Legacy / example eB2 day-level topics table. |

**Notebooks:** step 2 — [`profiles_pkl_to_csv.ipynb`](../notebooks/vq-vae_lda_pipeline/profiles_pkl_to_csv.ipynb); steps 3 and 5 use the eB2 table.

### `output_vq_vae/`

| File | Description |
|------|-------------|
| `profiles_per_sample_oncology.pkl` | Per-patient profile sequences (embedding IDs over time). |
| `decoded_embedding_vectors_a0.pkl` | Decoded behavioral vectors per embedding index (model `a0`). |

**Notebooks:** step 1 writes the profiles PKL; step 4 — [`profile_decodification.ipynb`](../notebooks/vq-vae_lda_pipeline/profile_decodification.ipynb).

---

## Conventions

- Patient key: `user` in daily summaries, `user_id` or `id` in LDA/clinical tables.
- Prefer `snake_case` file names.

## Access

If additional data cannot be shared openly, describe here how to request access (ethics committee, data transfer agreement, contact).
