# Scripts

Code is grouped by **stage** (`01_`…`04_`) and by **method**. The VQ-VAE Python package lives under `vqvae/`.

```
scripts/
├── utils/
├── vqvae/                      # VQ-VAE package (model, inference, plots)
├── 01_preprocess/              # lda/, vq-vae/
├── 02_univariate_analysis/     # lda/, vq-vae/
├── 03_analysis/
│   ├── lda/
│   ├── vq-vae/
│   ├── alarm/                  # rolling-burden alarm
│   └── revision/               # supporting analyses
└── 04_figures/                 # lda/, vq-vae/ → results/<method>/figures/
```

| Path | Role |
|------|------|
| `01_preprocess/` | Daily-summary cleaning helpers |
| `02_univariate_analysis/` | E.PD vs no-E.PD univariate analysis |
| `03_analysis/lda/` | LDA / topics / DCABPs |
| `03_analysis/alarm/` | Rolling-burden alarm (see [`alarm/README.md`](03_analysis/alarm/README.md)) |
| `03_analysis/revision/` | Supporting analysis scripts |
| `vqvae/` | Shared VQ-VAE library + related runners |
| `04_figures/` | Manuscript figure scripts |

**Data inputs:** checked dailies under [`data/daily_summaries/DB1|DB2|DB3/`](../data/daily_summaries/).  
**Outputs:** [`results/`](../results/) (and [`data/processed/`](../data/processed/) where noted in those READMEs).  
**Notebooks:** end-to-end example pipeline in [`notebooks/vq-vae_lda_pipeline/`](../notebooks/vq-vae_lda_pipeline/).

Environment: repo-root `.venv` + `requirements.txt` (see main [`README.md`](../README.md)).
