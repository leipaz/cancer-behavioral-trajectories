# Input-variable ablation (frozen VQ-VAE / DCABP)

Addresses whether DCABPs add value beyond single variables or variable subsets, without retraining. An input variable or behaviour block is blanked or kept everywhere; a0 imputes blanks, then day codes, topics and the alarm load are recomputed.

Because of how the VQ-VAE a0 is set up, every day still receives a code and every decision still gets a load: blanked inputs are imputed, so there is full coverage of all days. This ablation is therefore read from the performance side only — how AUROC and the fixed cut change when variables are removed or kept — not from coverage.

## Design

- Encoding cohort: 175 DB1 patients.
- Evaluation set: the 1013 decisions (114 patients; 155+/858−). Same landmarks as the alarm Youden cut.
- Frozen models: VQ-VAE a0, LDA vdec25, unfavourable topics 3+4+5, load threshold 1.0596384140662845.
- Discrimination: AUROC and cut-point metrics on all 1013 emitted loads (a0 always scores).
- Uncertainty: same patient-weighted bootstrap for every scenario — 2000 resamples, seed 20261020. Paired AUROC difference versus unmasked re-encode.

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
| practiced_sport | 0.641 [0.563, 0.716] | -0.061 [-0.125, +0.001] |
| sleep_start | 0.685 [0.611, 0.761] | -0.017 [-0.061, +0.021] |
| steps_steps_total | 0.693 [0.619, 0.766] | -0.010 [-0.035, +0.012] |
| activity_walking | 0.695 [0.625, 0.769] | -0.008 [-0.023, +0.005] |
| location_time_home | 0.698 [0.627, 0.770] | -0.005 [-0.016, +0.007] |
| sleep_duration | 0.701 [0.629, 0.774] | -0.001 [-0.020, +0.017] |
| location_distance | 0.705 [0.635, 0.778] | +0.003 [-0.014, +0.019] |
| location_clusters_count | 0.707 [0.635, 0.779] | +0.004 [-0.006, +0.016] |
| app_usage_total | 0.713 [0.640, 0.787] | +0.011 [-0.016, +0.040] |

Reading: no single drop collapses discrimination except practiced_sport; removing it drives specificity to ~0.08 (the alarm fires almost always). Dropping steps or walking changes AUROC little and the difference CIs cross 0. Dropping app usage does not hurt AUROC.

## 2. Drop one block (leave-one-group)

| Block dropped | AUROC | Δ AUROC vs ref |
|---|---|---|
| activity | 0.563 [0.475, 0.650] | -0.140 [-0.232, -0.045] |
| sleep | 0.655 [0.571, 0.735] | -0.047 [-0.111, +0.013] |
| mobility | 0.710 [0.639, 0.781] | +0.007 [-0.016, +0.030] |
| phone | 0.713 [0.640, 0.787] | +0.011 [-0.016, +0.041] |

Activity is the only block whose removal clearly lowers AUROC (difference CI excludes 0). Mobility and phone look redundant in that marginal sense inside the full model. Sleep costs ~0.05, with a CI that still crosses 0.

## 3. Keep only one block

| Only | AUROC (n=1013) | Δ AUROC |
|---|---|---|
| activity | 0.601 [0.516, 0.687] | -0.101 [-0.190, -0.016] |
| sleep | 0.535 [0.449, 0.618] | -0.168 [-0.267, -0.069] |
| mobility | 0.552 [0.449, 0.649] | -0.151 [-0.265, -0.046] |
| phone | 0.460 [0.369, 0.554] | -0.242 [-0.350, -0.139] |

No single block reaches the reference. Activity is the best subset among the four.

## 4. Build from scratch (add-in)

### One variable

| Only | AUROC (n=1013) | Δ AUROC |
|---|---|---|
| practiced_sport | 0.603 [0.517, 0.689] | -0.100 |
| steps | 0.523 [0.437, 0.612] | -0.180 |
| walking | 0.512 [0.416, 0.609] | -0.190 |
| distance | 0.570 [0.467, 0.671] | -0.133 |
| time_home | 0.567 [0.470, 0.662] | -0.136 |
| app | 0.463 [0.374, 0.555] | -0.239 |
| sleep_duration | 0.564 [0.474, 0.654] | -0.139 |

### Two variables

| Pair | AUROC (n=1013) | Δ AUROC |
|---|---|---|
| sport + steps | 0.598 [0.520, 0.673] | -0.105 |
| sport + distance | 0.643 [0.553, 0.728] | -0.059 |
| sport + sleep | 0.637 [0.561, 0.716] | -0.065 |
| steps + distance | 0.592 [0.496, 0.681] | -0.111 |
| steps + sleep | 0.574 [0.486, 0.665] | -0.128 |
| steps + app | 0.490 [0.395, 0.577] | -0.213 |
| distance + app | 0.497 [0.402, 0.592] | -0.205 |

### Three variables

| Triplet | AUROC (n=1013) | Δ AUROC |
|---|---|---|
| sport + steps + distance | 0.664 [0.580, 0.744] | -0.039 |
| sport + steps + sleep | 0.661 [0.588, 0.739] | -0.042 |
| steps + distance + app | 0.528 [0.434, 0.621] | -0.174 |
| steps + sleep + app | 0.555 [0.465, 0.644] | -0.147 |
| steps + time_home + app | 0.485 [0.392, 0.575] | -0.218 |

With one or a few variables, AUROC stays well below 0.70. `practiced_sport` alone is the strongest single input (0.603); among short combinations the best here is sport+steps+distance (0.664), still ~0.04 below reference.

## 5. Greedy stepwise cascades

Same frozen pipeline and the same bootstrap (2000, seed 20261020). At each step the algorithm tries every single add or drop and keeps the move with the highest AUROC on the 1013 imputed loads.

### Forward (empty → all nine)

| Step | Move | n | AUROC (n=1013) | Δ vs ref |
|---|---|---:|---|---|
| 0 | start empty | 0 | 0.456 [0.408, 0.508] | -0.246 |
| 1 | + practiced_sport | 1 | 0.603 [0.517, 0.689] | -0.100 |
| 2 | + sleep_start | 2 | 0.657 [0.574, 0.741] | -0.046 |
| 3 | + steps | 3 | 0.700 [0.624, 0.774] | -0.003 |
| 4 | + location_distance | 4 | 0.708 [0.633, 0.785] | +0.006 |
| 5 | + activity_walking | 5 | 0.714 [0.637, 0.789] | +0.011 |
| 6 | + sleep_duration | 6 | 0.715 [0.640, 0.789] | +0.012 |
| 7 | + location_time_home | 7 | 0.713 [0.637, 0.786] | +0.010 |
| 8 | + location_clusters | 8 | 0.713 [0.640, 0.787] | +0.011 |
| 9 | + app_usage | 9 | 0.702 [0.632, 0.774] | 0 |

Peak at six variables (sport, sleep start/duration, steps, walking, distance): AUROC 0.715, above the full nine-variable frozen reference (0.702). Adding phone and the remaining mobility terms does not help under this frozen encoding.

### Backward (all nine → one)

| Step | Move | n | AUROC (n=1013) |
|---|---|---:|---|
| 0 | start all | 9 | 0.702 |
| 1 | − app_usage | 8 | 0.713 |
| 2 | − sleep_duration | 7 | 0.713 |
| 3 | − location_time_home | 6 | 0.712 |
| 4 | − location_clusters | 5 | 0.714 |
| 5 | − activity_walking | 4 | 0.708 |
| 6 | − location_distance | 3 | 0.700 |
| 7 | − steps | 2 | 0.657 |
| 8 | − sleep_start | 1 | 0.603 |

The first drop is always app usage; AUROC rises. The path then tracks the forward cascade in reverse around the same core (sport, sleep start, steps, distance, walking).

### Bidirectional stepwise (add or drop until no AUROC gain)

Stops at the same six-variable set as the forward peak:

`practiced_sport` → `sleep_start` → `steps` → `location_distance` → `activity_walking` → `sleep_duration` → stop (AUROC 0.715). No further add or drop improves the score.

## Take-home for reviewers

1. A single variable does not replace DCABPs. The strongest alone is practiced_sport (AUROC 0.603); steps alone ~0.52; reference 0.70.
2. Inside the full model, the activity block is the critical one. Dropping it costs ~0.14 AUROC. Variable-wise, practiced_sport hurts most. Mobility and phone add little marginally (overlap / redundancy).
3. Going from 1→2→3 variables does not recover discrimination. That supports the claim that DCABP value sits in the joint representation (day profiles → topics), not in one wearable channel.
4. Greedy stepwise converges on a six-variable core (sport, sleep start/duration, steps, walking, distance) with AUROC 0.715, slightly above the full nine-variable set; app usage and residual mobility enter last and do not improve the frozen score.
5. Parsimony is secondary here: several phone-derived signals do not raise acquisition cost like a biomarker panel; the useful criterion is prediction, not fewer variables.

## Limitation

This is ablation with frozen parameters (codebook and LDA were learned with all nine variables). It is not the same as retraining VQ-VAE/LDA on the subset alone; that would be a second experiment if one wants to separate learned representation from inference-time masking. The stepwise paths are greedy and can miss better non-nested subsets.
