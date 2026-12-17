# Processed LDA / topics (by clinical DB)

Outputs of applying the **same** topic-extraction method (VQ-VAE profiles → LDA /
monthly DCABPs) to each clinical window. One folder per DB.

```
data/processed/lda/
├── DB1/          # topics_meses_*, rangos, audit, bloques…
├── DB2/          # + topics_mensuales_anclados_* when used
├── DB3/
├── user_embeddings_from_pkl.csv          # legacy / example pipeline
└── PD_cutoff_*Topics*.csv                # legacy / example pipeline
```

| Kind | Path |
|------|------|
| Monthly topic tables | `DB*/topics_meses_rangos_fechas.csv` (+ `.xlsx`) |
| Long block topics | `DB*/topics_bloques_rangos_long.csv` |
| DB2/DB3 anchored months | `DB*/topics_mensuales_anclados_long.csv` |
| Clinical paste with topics | `../clinical/DB*/fechas_cnio_oct_2_2026_con_topics.xlsx` |

Regenerate with `scripts/03_analysis/lda/run_monthly_topics_by_db.py` (writes under
`data/processed/lda/<DB>/`).

Figures, stability packs, and validation runs stay under `results/lda/`.
QC of dailys vs CNIO dates stays under `results/by_db/`.
