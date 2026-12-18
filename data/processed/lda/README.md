# Processed LDA / topics

Same topic-extraction method (VQ-VAE profiles → LDA / monthly DCABPs) applied per clinical window.

```
data/processed/lda/
├── DB1/          # topics_meses_*, rangos, audit, user_embeddings.csv …
├── DB2/
└── DB3/
```

| Kind | Path |
|------|------|
| DB1 embeddings | `DB1/user_embeddings.csv` |
| Monthly topic tables | `DB*/topics_meses_rangos_fechas.csv` (+ `.xlsx`) |
| Long month topics | `DB*/topics_mensuales_anclados_long.csv` |

Figures / stability / validation: [`results/lda/`](../../../results/lda/).  
Scripts: [`scripts/03_analysis/lda/`](../../../scripts/03_analysis/lda/).
