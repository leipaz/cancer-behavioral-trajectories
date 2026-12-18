# Results

Outputs from analysis scripts. Detail for each pack lives in that folder’s README.
Large or regenerable artefacts stay local (see `.gitignore`).

## Layout

```
results/
├── univariate/                 # E.PD vs no-E.PD matched stats + dens/hist figures
├── lda/                        # stability, VAL-2 summaries, paper figures
├── vq-vae/
│   ├── adequacy_external_pretraining/
│   ├── analysis_pretraining/   # held-out mental + VAL-SET (SAP)
│   ├── training_provenance/
│   ├── reconstruction_s3_may26/
│   └── figures/
├── alarm/
│   ├── frozen_lock/            # shared 1013/1019 lock CSVs
│   └── main_alarm/             # paper, teb2, granularity, report, tables
└── missingness/                # sensitivity, real coverage, variable ablation
```

| Path | Contents |
|------|----------|
| [`univariate/`](univariate/README.md) | Matched univariate tables + dens/hist figures |
| [`lda/`](lda/README.md) | Stability / VAL-2 thin delivery + figures |
| [`vq-vae/`](vq-vae/README.md) | Frozen-model adequacy and related packs |
| [`alarm/`](alarm/README.md) | Rolling-burden alarm (DB1 clock) |
| [`missingness/`](missingness/README.md) | Missingness / coverage / ablation packs |

Scripts under `scripts/03_analysis/` and `scripts/vqvae/` write here. Canonical **topic tables** for each DB are under [`data/processed/lda/`](../data/processed/lda/), not under `results/`.
