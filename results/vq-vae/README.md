# VQ-VAE results

Frozen **a0** model outputs and related analyses. Checkpoints live under
[`models/vq-vae/`](../../models/vq-vae/). Profiles PKL are local under
`data/processed/vq-vae/`.

```
results/vq-vae/
├── adequacy_external_pretraining/   # HDO vs mental training cohorts (frozen model)
├── analysis_pretraining/            # held-out mental + VAL-SET representation
├── training_provenance/             # who entered the VQ-VAE fit
├── reconstruction_s3_may26/         # May 2026 extract recon (summaries; patients_* local)
├── figures/
│   ├── embeddings/                  # example embedding panels
│   ├── mental_vs_cnio/
│   └── reconstructions/             # example patient reconstruction
└── tables/, models/                 # placeholders
```

**Local only (gitignore):** heavy `training_provenance/hdo_only*`,
`vqvae_hdo_*` refits, per-patient adequacy dumps, embedding pdf/json/csv
duplicates (png/svg kept; `a0_example.*` example set kept in full).
