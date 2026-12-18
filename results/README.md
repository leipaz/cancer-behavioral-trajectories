# Results

Analysis outputs. Each pack has its own short README.

```
results/
├── univariate/
├── lda/                        # stability, VAL-2, figures
├── vq-vae/                     # adequacy, analysis_pretraining, provenance, …
├── alarm/                      # frozen_lock/ + main_alarm/
└── missingness/                # sensitivity, coverage, ablation
```

| Path | Role |
|------|------|
| [`univariate/`](univariate/README.md) | Matched E.PD vs no-E.PD stats + figures |
| [`lda/`](lda/README.md) | Stability / VAL-2 + figures |
| [`vq-vae/`](vq-vae/README.md) | Frozen-model adequacy packs |
| [`alarm/`](alarm/README.md) | Rolling-burden alarm (DB1) |
| [`missingness/`](missingness/README.md) | Missingness / coverage / ablation |

Scripts: `scripts/03_analysis/` and `scripts/vqvae/`. Canonical topic tables: [`data/processed/lda/`](../data/processed/lda/).
