# Processed LDA / topics (by clinical DB)

Outputs of applying the **same** topic-extraction method (VQ-VAE profiles → LDA /
monthly DCABPs) to each clinical window. One folder per DB.

```
data/processed/lda/
├── DB1/          # topics_meses_*, rangos, audit, user_embeddings.csv …
├── DB2/          # + topics_mensuales_anclados_* when used
├── DB3/
├── user_embeddings_from_pkl.csv          # legacy alias (= DB1/user_embeddings.csv)
└── PD_cutoff_*Topics*.csv                # legacy / example pipeline
```

| Kind | Path |
|------|------|
| DB1 embeddings (canonical) | `DB1/user_embeddings.csv` |
| Monthly topic tables | `DB*/topics_meses_rangos_fechas.csv` (+ `.xlsx`) |
| Long month topics | `DB*/topics_mensuales_anclados_long.csv` |
| Clinical paste with topics | `../clinical/DB*/fechas_cnio_oct_2_2026_con_topics.xlsx` |
| Profiles PKL (local) | `../vq-vae/DB*/profiles_per_sample_<DB>_span_real_a0.pkl` |

Regenerate with:

```bash
python scripts/03_analysis/lda/run_monthly_topics_by_db.py --db DB1   # or DB2, DB3, all
```

Figures, stability packs, and validation runs stay under `results/lda/`.
QC of dailys vs CNIO dates can be regenerated under local `results/by_db/` (not versioned).

### DB2 note

`profiles_per_sample_DB2_span_real_a0.pkl` must exist under `data/processed/vq-vae/DB2/`
to regenerate DB2 topics; current topic tables are kept from the prior run.
