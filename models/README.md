# Models

Frozen checkpoints used by the pipelines.

```
models/
├── vq-vae/     # vqvae_a0.pt (+ a1/a2), preprocessing_scaler_vqvae.npz
└── lda/        # LDA_model_vdec25 + dictionary_LDA_vdec25.dict
```

| Path | Role |
|------|------|
| `vq-vae/vqvae_a0.pt` | Published / main VQ-VAE day-type encoder |
| `vq-vae/preprocessing_scaler_vqvae.npz` | Feature scaler for a0 |
| `lda/LDA_model_vdec25.*` | Published LDA (6 topics) |
| `lda/dictionary_LDA_vdec25.dict` | Matching gensim dictionary |

Training / adequacy packs: [`results/vq-vae/`](../results/vq-vae/). Topic tables: [`data/processed/lda/`](../data/processed/lda/).
