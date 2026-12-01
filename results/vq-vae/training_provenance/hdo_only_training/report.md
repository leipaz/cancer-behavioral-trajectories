# HDO-only training alternative

A development-only alternative replaces the frozen external VQ-VAE on HDO with **k-means alone** (no LDA). It uses the **same nested design as the final SAP validation**: ten repeats, five outer folds and four inner folds, with the stored seeds and `partitions.csv` from `anidada_estratificada_sap10` (verified identical). It is not a single hold-out. The reference is the external-vocabulary alarm (frozen VQ-VAE codebook + LDA) on the same 1,013 development landmarks.

This write-up compares that external pipeline to k-means fitted **without** `log1p` (frozen clip and fold-wise center/scale unchanged). The question is whether a representation fitted only inside HDO can match the external pipeline on discrimination. On matched AUROC it does not.

## How it was built

- Inside each training fold a k-means with K = 6 is fitted on the eight continuous daily variables of the training patients.
- The same frozen clip, then **no** `log1p`: raw clipped values enter the fold scaler. Center and scale are estimated inside the training fold only. A missing value is the training mean after scaling.
- Every day, including held-out days, receives one cluster index (0–5). That index is the day-level state: in each 30-day block the alarm uses the fraction of days in each cluster.
- Favourable and unfavourable clusters are labelled with the training-only **3/3 rule** on the patient's dominant cluster (Kaplan–Meier at 365 days). The block score is the share of unfavourable clusters; the landmark score is the sum of three consecutive blocks; the Youden cut is chosen on the inner held-out landmarks. The horizon is 120 days.
- VAL-SET is not used to fit or to choose the cut. Under the SAP, VAL-SET comes after algorithm freeze; this block stays development-only on the 1,013 landmarks.

## Development comparison (matched outers)

Metrics are means of per-repeat means over the outer refits scored by the k-means arm (49 of 50). External is restricted to those same outers.

| Arm | AUROC | Sens | Spec | Lead |
| --- | ---: | ---: | ---: | ---: |
| k-means only (no log1p) | 0.567 | 0.66 | 0.42 | 96 d |
| External on the same outers | 0.620 | 0.65 | 0.52 | 95 d |

k-means-only minus external: **−0.052 AUROC**, +0.01 sensitivity, −0.10 specificity and +0.7 days. The gap is discrimination and a more liberal cut, not lead time.

## How well clusters associate with F / U

Each day is scored alone (only that day’s eight variables). Association with outcome is measured after the fact by the 3/3 rule on the patient’s dominant cluster.

| Arm | Outer refits labelled F/U | Mean PFS gap (F − U) when labelled |
| --- | ---: | ---: |
| External LDA topics | 50 / 50 | 0.26 |
| k-means clusters (no log1p) | 50 / 50 | 0.29 |

When labelled, the PFS gap between F and U is at least as large as for LDA topics. In the 8-D daily space (clipped raw scale, then fold-scaled for distance), the mean scaled distance between F and U day clouds is about 1.00. Across labelled outers, F days tend to show more distance, walking and steps than U days; LDA topics are mixtures of VQ codes, so they are not the same 8-D objects — the fair joint summary is label success + PFS gap, not a shared feature table.

## Mini missingness probe (k-means only)

Same spirit as the artificial-missingness block for the frozen VQ-VAE alarm, but lighter: on each of the labelled outer refits that yield a cut the k-means and F/U map stay fixed; whole days are hidden at +10 / +30 / +50 % (scattered or one consecutive block), refilled as training means, clusters are re-assigned, and AUROC is recomputed on that outer’s landmarks (seeds 101–103). Absolute AUROC here is the nested k-means scale (~0.57), not the frozen full-cohort 0.70 of the VQ sensitivity report — compare **changes**.

| Scenario | Mean AUROC | Δ AUROC vs clean | Mean sens | Mean spec |
| --- | ---: | ---: | ---: | ---: |
| Baseline (clean) | 0.568 | 0 | 0.65 | 0.42 |
| +10 % scattered days | 0.566 | −0.001 | 0.62 | 0.46 |
| +30 % scattered days | 0.568 | ~0 | 0.52 | 0.55 |
| +50 % scattered days | 0.568 | ~0 | 0.39 | 0.67 |
| +10 % consecutive | 0.566 | −0.002 | 0.60 | 0.47 |
| +30 % consecutive | 0.562 | −0.005 | 0.47 | 0.59 |
| +50 % consecutive | 0.572 | +0.005 | 0.36 | 0.70 |

AUROC barely moves; **sensitivity collapses** as missingness rises (alarms turn off, specificity rises). That matches the qualitative pattern of the VQ+LDA missingness report under consecutive gaps. Empty days become “mean days” and dilute unfavourable mass.

## Reading

The external pipeline stays ahead on discrimination: on the same outers the gap is about **0.05 AUROC**, with higher specificity. Cluster–outcome association (PFS gap) is not weaker for HDO-only k-means, so the shortfall is not a failure to separate F from U after the fact, but weaker ranking of landmarks under the alarm score. The k-means-only arm is a stress test of fitting inside HDO with the same partitions; the main result is the AUROC gap versus the frozen external vocabulary.
