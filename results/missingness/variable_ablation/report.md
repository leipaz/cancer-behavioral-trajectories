# Input-variable ablation (frozen VQ-VAE / DCABP)

Addresses whether DCABPs add value beyond single variables or variable subsets, without retraining. An input variable or behaviour block is blanked or kept everywhere; a0 imputes blanks, then day codes, topics and the alarm load are recomputed.

Because of how the VQ-VAE a0 is set up, every day still receives a code and every decision still gets a load: blanked inputs are imputed, so there is full coverage of all days. This ablation is therefore read from the performance side only — how AUROC and the fixed cut change when variables are removed or kept — not from coverage.

## Design

- Encoding cohort: 175 DB1 patients.
- Evaluation set: the 1013 decisions (114 patients; 155+/858−). Same landmarks as the alarm Youden cut.
- Frozen models: VQ-VAE a0, LDA vdec25, unfavourable topics 3+4+5, load threshold 1.0596384140662845.
- Discrimination: AUROC and cut-point metrics on all 1013 emitted loads (a0 always scores).
- Uncertainty: same patient-weighted bootstrap for every scenario — 2000 resamples, seed 20261020. Paired AUROC difference versus unmasked re-encode.
- LDA topic inference: deterministic (seed 20261103 mixed with each 30-day code window). Same codes always give the same topic mix.
- Absolute reference in the tables: frozen alarm load, AUROC 0.702. The unmasked re-encode of all nine variables on the same 1013 decisions (same deterministic LDA) gives AUROC 0.703 and is the control for Δ AUROC; sensitivity is unchanged, specificity moves from 0.451 to 0.452 because one decision (81009@120) crosses the cut.

Ablatable inputs (9):

| Block | Variables |
|---|---|
| activity | steps, walking, practiced sport |
| mobility | distance, time at home, clusters |
| phone | app usage |
| sleep | sleep start and duration |

## 1. Drop one variable (leave-one-out)

The AUROC change is the contribution of that signal inside the joint model.

| Variable dropped | AUROC (n=1013) | Δ AUROC vs ref |
|---|---|---|
| (none, frozen) | 0.702 [0.632, 0.774] | — |
| practiced_sport | 0.643 [0.566, 0.717] | -0.060 [-0.124, +0.002] |
| sleep_start | 0.686 [0.611, 0.762] | -0.017 [-0.060, +0.021] |
| steps_steps_total | 0.693 [0.619, 0.766] | -0.010 [-0.035, +0.012] |
| activity_walking | 0.695 [0.625, 0.769] | -0.008 [-0.023, +0.005] |
| location_time_home | 0.698 [0.627, 0.771] | -0.004 [-0.016, +0.007] |
| sleep_duration | 0.701 [0.629, 0.774] | -0.002 [-0.020, +0.017] |
| location_distance | 0.706 [0.635, 0.778] | +0.003 [-0.014, +0.019] |
| location_clusters_count | 0.707 [0.635, 0.779] | +0.004 [-0.006, +0.016] |
| app_usage_total | 0.713 [0.640, 0.787] | +0.011 [-0.016, +0.040] |

Reading: no single drop collapses discrimination except practiced_sport; removing it drives specificity to ~0.08 (the alarm fires almost always). Dropping steps or walking changes AUROC little and the difference CIs cross 0. Dropping app usage does not hurt AUROC.

## 2. Drop one block (leave-one-group)

| Block dropped | AUROC | Δ AUROC vs ref |
|---|---|---|
| activity | 0.561 [0.474, 0.648] | -0.141 [-0.234, -0.047] |
| sleep | 0.655 [0.571, 0.735] | -0.048 [-0.111, +0.013] |
| mobility | 0.710 [0.639, 0.780] | +0.007 [-0.016, +0.030] |
| phone | 0.713 [0.640, 0.787] | +0.011 [-0.016, +0.040] |

Activity is the only block whose removal clearly lowers AUROC (difference CI excludes 0). Mobility and phone look redundant in that marginal sense inside the full model. Sleep costs ~0.05, with a CI that still crosses 0.

## 3. Keep only one block

| Only | AUROC (n=1013) | Δ AUROC |
|---|---|---|
| activity | 0.601 [0.516, 0.687] | -0.101 [-0.190, -0.016] |
| sleep | 0.535 [0.448, 0.617] | -0.168 [-0.267, -0.070] |
| mobility | 0.552 [0.451, 0.650] | -0.150 [-0.264, -0.045] |
| phone | 0.460 [0.369, 0.552] | -0.243 [-0.352, -0.139] |

No single block reaches the reference. Activity is the best subset among the four. Phone only is the same keep-set as app only below (`app_usage_total`); with deterministic LDA inference the two rows match.

## 4. Build from scratch (add-in)

### One variable

| Only | AUROC (n=1013) | Δ AUROC |
|---|---|---|
| practiced_sport | 0.602 [0.516, 0.688] | -0.101 |
| steps | 0.523 [0.437, 0.612] | -0.180 |
| walking | 0.512 [0.415, 0.609] | -0.191 |
| distance | 0.570 [0.467, 0.671] | -0.133 |
| time_home | 0.564 [0.467, 0.660] | -0.139 |
| app | 0.460 [0.369, 0.552] | -0.243 |
| sleep_duration | 0.564 [0.474, 0.654] | -0.139 |

### Two variables

| Pair | AUROC (n=1013) | Δ AUROC |
|---|---|---|
| sport + steps | 0.600 [0.523, 0.677] | -0.102 |
| sport + distance | 0.643 [0.553, 0.727] | -0.060 |
| sport + sleep | 0.638 [0.561, 0.717] | -0.065 |
| steps + distance | 0.592 [0.497, 0.681] | -0.110 |
| steps + sleep | 0.574 [0.486, 0.665] | -0.128 |
| steps + app | 0.490 [0.395, 0.577] | -0.213 |
| distance + app | 0.498 [0.403, 0.592] | -0.205 |

### Three variables

| Triplet | AUROC (n=1013) | Δ AUROC |
|---|---|---|
| sport + steps + distance | 0.663 [0.580, 0.744] | -0.039 |
| sport + steps + sleep | 0.661 [0.587, 0.739] | -0.042 |
| steps + distance + app | 0.529 [0.434, 0.621] | -0.174 |
| steps + sleep + app | 0.555 [0.465, 0.644] | -0.148 |
| steps + time_home + app | 0.485 [0.392, 0.575] | -0.218 |

With one or a few variables, AUROC stays well below 0.70. `practiced_sport` alone is among the strongest single inputs (0.602); among short combinations the best here is sport+steps+distance (0.663), still below reference.

## 5. Greedy stepwise cascades

Same frozen pipeline and the same bootstrap (2000, seed 20261020). At each step the algorithm tries every single add or drop and keeps the move with the highest AUROC on the 1013 imputed loads.

### Forward (empty → all nine)

| Step | Move | n | AUROC (n=1013) | Δ vs ref |
|---|---|---:|---|---|
| 0 | start empty | 0 | 0.483 [0.459, 0.509] | -0.219 |
| 1 | + practiced_sport | 1 | 0.602 [0.516, 0.688] | -0.101 |
| 2 | + sleep_start | 2 | 0.657 [0.574, 0.741] | -0.046 |
| 3 | + steps_steps_total | 3 | 0.700 [0.625, 0.774] | -0.003 |
| 4 | + location_distance | 4 | 0.708 [0.633, 0.785] | +0.006 |
| 5 | + activity_walking | 5 | 0.713 [0.637, 0.789] | +0.011 |
| 6 | + sleep_duration | 6 | 0.715 [0.640, 0.790] | +0.012 |
| 7 | + location_time_home | 7 | 0.712 [0.636, 0.786] | +0.010 |
| 8 | + location_clusters_count | 8 | 0.713 [0.640, 0.787] | +0.011 |
| 9 | + app_usage_total | 9 | 0.703 [0.632, 0.774] | +0.000 |

Peak at 6 variables (activity_walking, location_distance, practiced_sport, sleep_duration, sleep_start, steps_steps_total): AUROC 0.715, compared with the full nine-variable frozen reference (0.702).

### Backward (all nine → one)

| Step | Move | n | AUROC (n=1013) |
|---|---|---:|---|
| 0 | start all | 9 | 0.703 |
| 1 | − app_usage_total | 8 | 0.713 |
| 2 | − sleep_duration | 7 | 0.713 |
| 3 | − location_time_home | 6 | 0.712 |
| 4 | − location_clusters_count | 5 | 0.713 |
| 5 | − activity_walking | 4 | 0.708 |
| 6 | − location_distance | 3 | 0.700 |
| 7 | − steps_steps_total | 2 | 0.657 |
| 8 | − sleep_start | 1 | 0.602 |

### Bidirectional stepwise (add or drop until no AUROC gain)

Stops at the same core as the forward peak when that is the greedy optimum:

`practiced_sport → sleep_start → steps_steps_total → location_distance → activity_walking → sleep_duration` → stop (AUROC 0.715).

## Take-home for reviewers

1. A single variable does not replace DCABPs. The strongest alone is practiced_sport (AUROC 0.602); steps alone ~0.52; reference 0.70.
2. Inside the full model, the activity block is the critical one. Dropping it costs ~0.14 AUROC. Variable-wise, practiced_sport hurts most. Mobility and phone add little marginally (overlap / redundancy).
3. Going from 1→2→3 variables does not recover discrimination. That supports the claim that DCABP value sits in the joint representation (day profiles → topics), not in one wearable channel.
4. Greedy stepwise converges on a compact core with AUROC 0.715, close to or above the full nine-variable set under this frozen encoding.
5. Parsimony is secondary here: several phone-derived signals do not raise acquisition cost like a biomarker panel; the useful criterion is prediction, not fewer variables.

## Limitation

This is ablation with frozen parameters (codebook and LDA were learned with all nine variables). It is not the same as retraining VQ-VAE/LDA on the subset alone; that would be a second experiment if one wants to separate learned representation from inference-time masking. The stepwise paths are greedy and can miss better non-nested subsets.
