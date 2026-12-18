# VQ-VAE results

Frozen **a0** adequacy and related packs. Checkpoints: [`models/vq-vae/`](../../models/vq-vae/).

```
results/vq-vae/
├── adequacy_external_pretraining/
├── analysis_pretraining/            # held-out mental + VAL-SET representation
├── training_provenance/
├── reconstruction_s3_may26/
└── figures/
```

| Path | Role |
|------|------|
| `adequacy_external_pretraining/` | HDO vs mental training cohorts |
| [`analysis_pretraining/`](analysis_pretraining/) | Held-out representation summaries |
| `training_provenance/` | Who entered the VQ-VAE fit |
| `reconstruction_s3_may26/` | Reconstruction summaries |
