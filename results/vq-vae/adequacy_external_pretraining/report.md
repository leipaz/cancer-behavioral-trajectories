# Adequacy of the external pretraining for HDO

The VQ-VAE a0, its scaler and the 6-topic LDA stay frozen. Nothing is refit. The aim is to see how the model represents HDO patients and whether that reading changes when the external corpus is inspected. A good reconstruction, or a different topic mix across cohorts, does not by itself show absence of bias or clinical relevance.

## Cohorts

Four cohorts are taken from the psychiatric training corpus of the frozen VQ-VAE: Eating disorders, Prevention of cognitive impairment, Suicide prevention and Depression / Anxiety disorders. Complete held-out cohorts from those programmes are not available here, so the comparison uses training patients and states that expressly. HDO is the study cohort and was not part of the fit. The same frozen model is read on both sides at several levels — reconstruction and quantization, topic occupation, vocabulary use and individual examples — to see how HDO is represented and whether that reading depends on the external corpus. A similar reconstruction, or a different topic mix, does not by itself show absence of bias or clinical relevance.

Age and coverage are reported because they can contribute to differences in topic occupation. Age is in the HDO clinical file and is not available for the external cohorts.

| Cohort | Patients | Observed days | Median days | Median coverage | Median age |
| --- | ---: | ---: | ---: | ---: | ---: |
| HDO | 175 | 48,048 | 207 | 0.61 | 61 |
| Eating disorders | 2,464 | 310,311 | 66 | 0.21 | not available |
| Prevention of cognitive impairment | 182 | 5,024 | 14 | 0.40 | not available |
| Suicide prevention | 2,555 | 375,015 | 75 | 0.26 | not available |
| Depression / Anxiety disorders | 149 | 19,657 | 102 | 0.53 | not available |

Observed days are participant-dates with at least one of the eight continuous variables present after the frozen clip, on the densified calendar from the first to the last recorded day. The table column is the sum across patients; Median days is the median of that count per patient. Coverage is the share of observed continuous cells over the same densified calendar (8 variables × calendar days). The binary weekend indicator is not one of those eight variables. 1 HDO patient, 395 Eating disorders patients, 23 Prevention of cognitive impairment patients and 64 Suicide prevention patients have no day with a continuous variable inside range. They do not enter the error, the topics or the vocabulary.

## 1. Reconstruction and quantization

The same frozen preprocessing: clipping, `log1p` on the positive variables and the `vqvae_a0` scaler. Error is computed only on continuous components that were actually observed. Weekend is excluded. Quantization distance is the Euclidean distance from the continuous embedding to the nearest code, on days with at least one observed continuous variable. A zero-filled gap stays inside the sequence the encoder sees; it does not enter the error.

| Cohort | Scaled MAE | Median distance (p10–p90) | Median margin per patient | Median probability of the code |
| --- | ---: | ---: | ---: | ---: |
| HDO | 0.36 | 6.5 (3.7–11.5) | 1.03 | 0.48 |
| Eating disorders | 0.31 | 4.8 (2.6–9.2) | 0.98 | 0.45 |
| Prevention of cognitive impairment | 0.33 | 6.0 (3.4–10.4) | 0.95 | 0.46 |
| Suicide prevention | 0.34 | 4.9 (2.3–10.3) | 0.92 | 0.42 |
| Depression / Anxiety disorders | 0.36 | 6.8 (3.7–12.4) | 1.17 | 0.52 |

Mean absolute error in the scaled space, by variable. In parentheses, the median absolute error in original units.

| Variable | HDO | Eating disorders | Prevention of cognitive impairment | Suicide prevention | Depression / Anxiety disorders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sleep onset | 0.19 (1448) | 0.16 (1201) | 0.16 (1269) | 0.19 (1461) | 0.19 (1479) |
| Distance | 0.41 (4456) | 0.33 (6800) | 0.40 (3226) | 0.34 (4431) | 0.37 (4656) |
| Time at home | 0.37 (186) | 0.33 (112) | 0.33 (166) | 0.32 (138) | 0.38 (164) |
| Sleep duration | 0.38 (3235) | 0.38 (3454) | 0.40 (3934) | 0.47 (4197) | 0.47 (3970) |
| Walking | 0.40 (1071) | 0.33 (1077) | 0.34 (924) | 0.36 (855) | 0.37 (1072) |
| App use | 0.35 (2318) | 0.32 (2880) | 0.32 (1800) | 0.37 (2543) | 0.38 (3009) |
| Places | 0.35 (1) | 0.31 (1) | 0.30 (1) | 0.27 (1) | 0.33 (1) |
| Steps | 0.46 (2399) | 0.33 (1502) | 0.37 (1568) | 0.38 (1259) | 0.37 (1730) |

Correlation, in the scaled space, between the observed value and the reconstruction.

| Variable | HDO | Eating disorders | Prevention of cognitive impairment | Suicide prevention | Depression / Anxiety disorders |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sleep onset | 0.94 | 0.97 | 0.96 | 0.96 | 0.96 |
| Distance | 0.71 | 0.77 | 0.70 | 0.81 | 0.72 |
| Time at home | 0.76 | 0.87 | 0.79 | 0.84 | 0.79 |
| Sleep duration | 0.75 | 0.82 | 0.81 | 0.82 | 0.76 |
| Walking | 0.79 | 0.80 | 0.80 | 0.82 | 0.77 |
| App use | 0.83 | 0.85 | 0.90 | 0.89 | 0.80 |
| Places | 0.57 | 0.77 | 0.49 | 0.74 | 0.66 |
| Steps | 0.73 | 0.81 | 0.73 | 0.81 | 0.76 |

HDO by tumor. The median is across patients, not across cells.

| Tumor | Patients | Median MAE | Median distance | Median coverage |
| --- | ---: | ---: | ---: | ---: |
| Breast | 109 | 0.34 | 6.3 | 0.57 |
| Colorectal | 24 | 0.34 | 6.5 | 0.67 |
| Lung | 42 | 0.36 | 6.8 | 0.69 |

HDO by center.

| Center | Patients | Median MAE | Median distance | Median coverage |
| --- | ---: | ---: | ---: | ---: |
| ICO Bellvitge | 28 | 0.34 | 6.3 | 0.61 |
| Fuenlabrada | 24 | 0.37 | 7.4 | 0.79 |
| CHUAC | 23 | 0.35 | 6.1 | 0.57 |
| Son Espases | 22 | 0.34 | 5.7 | 0.57 |
| Virgen Macarena | 22 | 0.34 | 6.7 | 0.72 |
| La Princesa | 19 | 0.36 | 6.8 | 0.70 |
| Navarra | 15 | 0.35 | 6.3 | 0.59 |
| Clínico Valencia | 14 | 0.32 | 5.8 | 0.38 |
| San Pedro de Alcántara | 8 | 0.30 | 5.4 | 0.47 |

Patient-level error is in `reconstruction_by_patient.csv`. A similar MAE across cohorts means the observed day is recovered with a similar residual. It does not show that the representation is free of bias.

## 2. Topic occupation

The same frozen LDA, with the same rule in every cohort. A patient enters if they have at least 15 observed days (days with at least one continuous variable in range). Each document is that patient's full sequence of VQ codes; the LDA returns one topic mix per patient. This matches the patient-level assignment used with the monthly collapsed pipeline (minimum 15 embeddings, then the whole sequence). In mental health the topics are read as T0–T5. The oncological prognostic meaning of favorable or unfavorable is not transferred to them.

The comparison is descriptive. The distributions do not need to differ for the representation to be considered valid. Age is not available for the external reference. Coverage and duration are, in the cohort table: a longer follow-up or a different coverage can change the mix even when the model is the same.

Mean topic mix across patients. Each patient with a topic assignment has equal weight.

| Cohort | Patients | T0 | T1 | T2 | T3 | T4 | T5 | JS versus HDO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HDO | 170 | 0.02 | 0.17 | 0.25 | 0.17 | 0.19 | 0.19 | 0.000 |
| Eating disorders | 1,742 | 0.09 | 0.05 | 0.50 | 0.11 | 0.17 | 0.08 | 0.061 |
| Prevention of cognitive impairment | 88 | 0.03 | 0.15 | 0.37 | 0.11 | 0.10 | 0.23 | 0.018 |
| Suicide prevention | 1,979 | 0.10 | 0.07 | 0.31 | 0.15 | 0.24 | 0.12 | 0.031 |
| Depression / Anxiety disorders | 143 | 0.02 | 0.12 | 0.31 | 0.31 | 0.12 | 0.11 | 0.022 |

HDO by tumor, the same patient-level mean of full-sequence topic mixes.

| Tumor | Patients | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Breast | 107 | 0.03 | 0.19 | 0.28 | 0.18 | 0.21 | 0.12 |
| Colorectal | 22 | 0.02 | 0.20 | 0.27 | 0.11 | 0.14 | 0.27 |
| Lung | 41 | 0.01 | 0.10 | 0.19 | 0.20 | 0.19 | 0.31 |

HDO by age tertile, only patients with at least 15 observed days and age in the clinical file. This remains descriptive.

| Age tertile | Patients | Median age | Median coverage | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28–54 | 59 | 48 | 0.61 | 0.02 | 0.16 | 0.42 | 0.14 | 0.19 | 0.06 |
| 55–66 | 63 | 62 | 0.62 | 0.02 | 0.18 | 0.20 | 0.21 | 0.20 | 0.20 |
| 67–88 | 48 | 71 | 0.66 | 0.03 | 0.16 | 0.12 | 0.17 | 0.19 | 0.32 |

## 3. Vocabulary use

Codes from the 256-entry codebook used on observed days. The effective number is the exponential of the entropy. It is used to see whether the assignment collapses or one code takes over a follow-up as an artifact. Uniform occupation of the 256 codes is not required, and neither is a large number of codes per patient.

| Cohort | Codes used | Effective number | Mass of the most frequent | Mass of the top 10 | Most frequent code |
| --- | ---: | ---: | ---: | ---: | ---: |
| HDO | 254 / 256 | 187 | 1.8 % | 14.2 % | 76 |
| Eating disorders | 256 / 256 | 177 | 2.4 % | 18.3 % | 247 |
| Prevention of cognitive impairment | 248 / 256 | 157 | 2.3 % | 18.0 % | 243 |
| Suicide prevention | 256 / 256 | 205 | 1.5 % | 12.5 % | 184 |
| Depression / Anxiety disorders | 254 / 256 | 183 | 2.0 % | 13.7 % | 125 |

By patient, within bands of observed duration. The median effective number and the share of the most used code. A short band accumulates fewer codes without that being a collapse.

| Cohort | Duration | Patients | Median days | Median codes | Median effective number | Share of the top code |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HDO | 1–29 days | 12 | 20 | 12 | 9.7 | 16.7 % |
| HDO | 30–89 days | 27 | 64 | 37 | 26.8 | 10.3 % |
| HDO | 90–179 days | 33 | 142 | 61 | 46.9 | 7.1 % |
| HDO | 180 days or more | 102 | 368 | 106 | 68.7 | 6.4 % |
| Eating disorders | 1–29 days | 510 | 9 | 8 | 7.1 | 23.1 % |
| Eating disorders | 30–89 days | 493 | 56 | 30 | 25.1 | 11.1 % |
| Eating disorders | 90–179 days | 418 | 128 | 53 | 37.9 | 9.5 % |
| Eating disorders | 180 days or more | 648 | 288 | 87 | 55.1 | 7.2 % |
| Prevention of cognitive impairment | 1–29 days | 114 | 12 | 9 | 8.4 | 20.0 % |
| Prevention of cognitive impairment | 30–89 days | 26 | 42 | 28 | 24.5 | 11.0 % |
| Prevention of cognitive impairment | 90–179 days | 18 | 118 | 52 | 34.8 | 9.3 % |
| Prevention of cognitive impairment | 180 days or more | 1 | 220 | 68 | 50.8 | 6.4 % |
| Suicide prevention | 1–29 days | 783 | 9 | 8 | 7.7 | 20.0 % |
| Suicide prevention | 30–89 days | 532 | 55 | 32 | 26.6 | 10.3 % |
| Suicide prevention | 90–179 days | 477 | 128 | 58 | 44.1 | 8.0 % |
| Suicide prevention | 180 days or more | 699 | 321 | 97 | 62.5 | 6.9 % |
| Depression / Anxiety disorders | 1–29 days | 10 | 12 | 10 | 9.6 | 13.4 % |
| Depression / Anxiety disorders | 30–89 days | 30 | 82 | 40 | 31.9 | 9.2 % |
| Depression / Anxiety disorders | 90–179 days | 79 | 104 | 51 | 37.4 | 9.7 % |
| Depression / Anxiety disorders | 180 days or more | 30 | 237 | 89 | 60.5 | 6.1 % |

## Days covered by the most used day-types

Each observed day counts once. The five most used codes cover 6.9% of Suicide prevention days and 10.5% of Eating disorders days. Each cohort's own top 25 cover 25.1% to 36.2% of its observed days. At 50 codes, the highest share is 56.1%.

## The 25 day-types with the highest mean share

These 25 codes are ranked by the mean share across the five cohorts, so each cohort has the same weight. Together they cover 23.3% of HDO days, 28.5% of Eating disorders days, 34.2% of Prevention of cognitive impairment days, 18.3% of Suicide prevention days, 24.0% of Depression / Anxiety disorders days. The largest single share is code 247 in Eating disorders, 2.4% of that cohort's days. Codes in the own top 25 of every cohort: 125.

## 4. Individual examples

The six examples are HDO patients with at least 30 observed days. The criterion is written on each row. If a patient has already been selected, the next one is taken. The day is the VQ-VAE representation: code, distance, margin over the second code and that day's error. The patient mix is the LDA summary on that patient's full observed-code sequence. They are not the same object.

| Patient | Tumor | Center | Criterion | Days | Coverage | MAE | Effective number | Share of the top code | Median distance |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 91017 | Breast | CHUAC | Closest to the HDO median in error, coverage, effective number of codes and distance to the code | 207 | 0.64 | 0.35 | 52.8 | 6.3 % | 5.8 |
| 51008 | Breast | Son Espases | Lowest coverage among follow-ups of at least 30 observed days | 47 | 0.06 | 0.31 | 20.8 | 12.8 % | 3.1 |
| 31012 | Breast | Clínico Valencia | Highest reconstruction error among high coverage (75th percentile or above) | 198 | 0.93 | 0.52 | 40.3 | 7.1 % | 10.5 |
| 62001 | Colorectal | Navarra | Highest concentration on a single code among follow-ups of at least 90 days | 97 | 0.64 | 0.38 | 14.6 | 27.8 % | 9.1 |
| 41023 | Breast | ICO Bellvitge | Highest effective number of codes among follow-ups of at least 90 days | 360 | 0.65 | 0.41 | 124.0 | 2.8 % | 6.8 |
| 21002 | Breast | La Princesa | Highest quantization distance among coverage at or above the median | 317 | 0.93 | 0.41 | 25.5 | 12.0 % | 12.8 |

Days chosen within each patient: lowest error, median error and highest error. When days with at least four observed continuous variables exist, the choice is made among them. 51008 has no such day: those days are chosen among days with any observed variable, and each contributes a single one. This is the low-coverage case.

| Patient | Day | Date | Code | Distance | Margin | Day error | Observed variables |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 91017 | Lowest-error day | 2025-09-05 | 128 | 7.34 | 0.79 | 0.12 | 5 |
| 91017 | Median-error day | 2025-07-18 | 35 | 4.60 | 0.66 | 0.35 | 5 |
| 91017 | Highest-error day | 2025-03-07 | 66 | 11.03 | 0.85 | 0.80 | 5 |
| 51008 | Lowest-error day | 2024-09-07 | 184 | 2.89 | 2.71 | 0.00 | 1 |
| 51008 | Median-error day | 2024-10-22 | 96 | 2.30 | 0.72 | 0.28 | 1 |
| 51008 | Highest-error day | 2024-10-04 | 21 | 3.15 | 1.30 | 0.66 | 1 |
| 31012 | Lowest-error day | 2025-04-29 | 161 | 6.84 | 1.00 | 0.26 | 6 |
| 31012 | Median-error day | 2025-05-08 | 125 | 8.18 | 4.29 | 0.52 | 8 |
| 31012 | Highest-error day | 2025-08-23 | 20 | 11.37 | 0.17 | 0.96 | 7 |
| 62001 | Lowest-error day | 2023-09-03 | 120 | 8.70 | 0.94 | 0.10 | 4 |
| 62001 | Median-error day | 2023-08-13 | 61 | 10.03 | 1.81 | 0.35 | 7 |
| 62001 | Highest-error day | 2023-08-07 | 97 | 17.05 | 1.79 | 1.10 | 4 |
| 41023 | Lowest-error day | 2025-04-11 | 225 | 8.61 | 3.87 | 0.10 | 7 |
| 41023 | Median-error day | 2024-09-24 | 117 | 5.16 | 1.94 | 0.41 | 8 |
| 41023 | Highest-error day | 2025-05-13 | 92 | 9.10 | 0.29 | 0.89 | 6 |
| 21002 | Lowest-error day | 2023-12-19 | 208 | 7.78 | 1.54 | 0.18 | 8 |
| 21002 | Median-error day | 2023-06-05 | 224 | 13.27 | 5.09 | 0.39 | 8 |
| 21002 | Highest-error day | 2024-03-25 | 125 | 11.03 | 1.09 | 0.85 | 8 |

Full-sequence LDA mix for these patients. This summarizes the follow-up. It is not the code of the day.

| Patient | Observed days | T0 | T1 | T2 | T3 | T4 | T5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 91017 | 207 | 0.00 | 0.16 | 0.79 | 0.04 | 0.00 | 0.01 |
| 51008 | 47 | 0.16 | 0.00 | 0.00 | 0.00 | 0.83 | 0.00 |
| 31012 | 198 | 0.00 | 0.52 | 0.00 | 0.28 | 0.00 | 0.20 |
| 62001 | 97 | 0.00 | 0.00 | 0.00 | 0.00 | 0.07 | 0.92 |
| 41023 | 360 | 0.10 | 0.28 | 0.27 | 0.16 | 0.10 | 0.08 |
| 21002 | 317 | 0.00 | 0.48 | 0.00 | 0.47 | 0.00 | 0.04 |

## Reading

The comparison uses four psychiatric training cohorts and HDO. The observed day is reconstructed on both sides, with the error and quantization distance in the tables. Topic occupation uses the same rule on every cohort: at least 15 observed days, then one LDA mix on the full code sequence; any difference is read together with coverage and duration, and without age in the external cohort. The vocabulary is inspected for collapse or a code that takes over a follow-up, not to require that all 256 codes appear. The examples separate the quantized day from the LDA summary.
