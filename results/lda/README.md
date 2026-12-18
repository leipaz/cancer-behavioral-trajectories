# LDA results (thin delivery)

Topic-model **analysis outputs** (figures, stability, VAL-2 summaries).  
Canonical topic **tables / embeddings** live under [`data/processed/lda/`](../../data/processed/lda/).  
Published weights: [`models/lda/`](../../models/lda/).

```
results/lda/
├── K_selection_coherence_note.md
├── tables/                 # top terms, monthly predominant topics
├── figures/                # paper / methods figures (not fold-level plots)
├── stability/              # K-selection + seed/resample stability + monthly-alarm panel
└── val_2/                  # nested / stratified / LOCO / SAP-10 summaries (no CV models)
    ├── anidada/
    ├── anidada_estratificada/   # includes objetivo.csv (1013 lock used downstream)
    ├── anidada_estratificada_sap10/
    └── loco/
```

## Versioned vs local

**Tracked:** notes, summary CSV/JSON, delivery figures, VAL-2 manifests / alarm tables / partitions.

**Local only (gitignore):** CV fold LDA binaries (`**/models/`, `.gensim*`), fold KM curves (`**/fu/curvas/`), `stability/revision/` duplicates, `per_point_scores.csv`, replica model archives, and heavy `block_probabilities` / `bloques_puf` / `topic_probabilities` tables.

Regenerate heavy artefacts with scripts under [`scripts/03_analysis/lda/`](../../scripts/03_analysis/lda/).
