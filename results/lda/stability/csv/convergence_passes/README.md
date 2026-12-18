# Passes convergence check

Checks whether stability replicates at **100** gensim `passes` are under-trained vs higher budgets (1000 / 5000). Same locked design as the main stability pack; published reference uses `passes=100000`.

Headline: on this design, **100 passes** already matches 1000/5000 for topic profiles and patient pUF — replicate budget stays at 100.

| Output | Role |
|--------|------|
| `design_meta.json` | Locked seeds / masks / budgets |
| `pairwise_100_vs_higher.csv` | 100 vs higher budgets |
| `snapshots_by_budget.csv` | Metrics per budget |
| `figures/` | Agreement + bound curve |
