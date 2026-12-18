# Daily summaries

Canonical **checked dailies** per clinical window. Topic / LDA outputs live under [`../processed/lda/DB*/`](../processed/lda/).

| Path | Role |
|------|------|
| `DB1/daily_summary_checked.csv` | Filtered to DB1 window |
| `DB2/daily_summary_checked.csv` | Filtered to DB2 window |
| `DB2/daily_summary_from_study_start_to_fin_DB2.csv` | Extended span when topics are anchored on study start |
| `DB3/daily_summary_checked.csv` | Filtered to DB3 window |

Clinical dates: [`../processed/clinical/DB*/`](../processed/clinical/).  
Densified VQ-VAE inputs: `../processed/vq-vae/DB*/` (not in this folder).

Root-level `oncology_*` / older extracts are **legacy**; prefer `DB1/` / `DB2/` / `DB3/` for new work.
