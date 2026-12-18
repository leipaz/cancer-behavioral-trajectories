# VQ-VAE results (thin delivery)

Frozen **a0** model outputs and revision analyses. Checkpoints live under
[`models/vq-vae/`](../../models/vq-vae/). Profiles PKL are local under
`data/processed/vq-vae/`.

```
results/vq-vae/
├── adequacy_external_pretraining/   # HDO vs mental training cohorts (frozen model)
├── analysis_pretraining/            # held-out mental + VAL-SET (SAP 17.4)
├── training_provenance/             # who entered the VQ-VAE fit
├── reconstruction_s3_may26/         # May 2026 extract recon (summaries; patients_* local)
├── figures/
│   ├── embeddings/                  # example embedding panels
│   ├── mental_vs_cnio/
│   └── reconstructions/             # example patient reconstruction (collaborator)
└── tables/, models/                 # placeholders
```

**Local only (gitignore):** heavy `training_provenance/hdo_only*`,
`vqvae_hdo_*` refits, per-patient adequacy dumps, embedding pdf/json/csv
duplicates (png/svg kept; collaborator `a0_example.*` kept in full).

Do not remove collaborator files under `figures/embeddings/embedding_probabilities_a0_example.*`
or `figures/reconstructions/patient_11001_*` without coordination.
