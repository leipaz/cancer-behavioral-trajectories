# Provenance — variable ablation

- Encode: all DB1 daily patients (n=175)
- Sport rule: `practiced_sport_counts_only_when_any_activity_recorded`
- Alarm / landmarks: 1013 decisions in `objetivo.csv` (114 patients; 155+ / 858−)
- Every scenario emits 1013 loads (VQ-VAE a0 imputes blanked inputs)
- Coverage / `valid`: each of three 30-day blocks has ≥15 days with at least one **kept** measurement
- Models fixed: `vqvae_a0.pt`, `LDA_model_vdec25`, unfavourable topics 3+4+5, threshold 1.0596384140662845
- No missingness seeds (deterministic full-column / full-group masks)
- Uncertainty: **patient-weighted bootstrap**, 2000 resamples, seed 20261020 — same method/seed as alarm teb2 Youden; paired AUROC vs unmasked re-encode
- Reference row = frozen stored load (`AUC_W`) with that same bootstrap — AUROC 0.702, sens 0.884, spec 0.451, PPV 0.225, TP/FN/FP/TN 137/18/471/387
- LDA topic inference: deterministic. Seed `LDA_INFER_SEED=20261103` (val_2) mixed with the 30-day code window before each `get_document_topics`; same codes ⇒ same topic mix
- Families: leave-one-out, leave-one-group, keep-only-group, add-in, stepwise
- Script: `scripts/03_analysis/alarm/run_variable_ablation.py` (+ `run_variable_stepwise.py`)
- Outputs: `performance_by_scenario.csv`, `landmarks/`, `stepwise/`, `report.md`, `PROVENANCE.json`
