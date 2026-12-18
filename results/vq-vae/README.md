# VQ-VAE results

Frozen **a0** model outputs and related analyses. Checkpoints live under
[`models/vq-vae/`](../../models/vq-vae/). Profiles PKL are local under
`data/processed/vq-vae/`.

```
results/vq-vae/
├── adequacy_external_pretraining/   # HDO vs mental training cohorts (frozen model)
├── analysis_pretraining/            # held-out mental + VAL-SET representation
├── training_provenance/             # who entered the VQ-VAE fit
├── reconstruction_s3_may26/         # May 2026 extract reconstruction summaries
├── figures/
│   ├── embeddings/                  # example embedding panels
│   ├── mental_vs_cnio/
│   └── reconstructions/             # example patient reconstruction
└── tables/, models/                 # placeholders
```
