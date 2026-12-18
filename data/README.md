# Data

Study datasets. The **VQ-VAE → LDA** notebooks use the paths marked below; other folders are additional processed study data.

```
data/
├── daily_summaries/              # DB1|DB2|DB3 checked dailies (+ legacy root files)
├── output_vq_vae/                # example pipeline profiles / decoded vectors
├── processed/
│   ├── clinical/                 # DB*/ dates + alarm clock; legacy root tables
│   ├── lda/                      # DB*/ topics / embeddings
│   ├── vq-vae/                   # densified inputs / profiles by DB (local)
│   ├── univariate/               # matching inputs for univariate pack
│   ├── DCABPs/, DNA/, RNA/, …
│   └── …
└── references/
```

| Path | Role |
|------|------|
| [`daily_summaries/DB*/`](daily_summaries/) | Canonical checked dailies per clinical window |
| [`processed/clinical/DB*/`](processed/clinical/) | Clinic dates (+ DB1 alarm clock) |
| [`processed/lda/DB*/`](processed/lda/) | Topic / embedding tables per DB |
| `output_vq_vae/` | Example notebook profiles PKL + decoded vectors |

**Pipeline:** same method for every DB — only the daily and clinical dates change. See [`notebooks/vq-vae_lda_pipeline/`](../notebooks/vq-vae_lda_pipeline/).

Patient key: `user` in dailies; `user_id` / `id` in LDA / clinical tables.
