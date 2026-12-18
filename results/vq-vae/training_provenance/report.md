# Provenance of the external VQ-VAE training corpus

This block characterizes the corpus on which the VQ-VAE applied to HDO was trained, including the oncology programme present in the March 2024 eB2 extract, and the identifier overlap with HDO/CNIO.

## Training objective

The vq-vae pretraining loss is reconstruction of the ten behavioral variables: mean squared error on the continuous and count variables, class-weighted binary cross-entropy on Weekend and Practiced Sport, a commitment term, and an exponential moving average for the codebook. The checkpoint minimizes that validation objective on entries that remain visible to the model. Synthetically hidden entries do not enter the selection. Emotion valence, clinician suicide-risk events, PHQ-9 item 9 and WHODAS are downstream targets. Those tasks consume the frozen daily codes. They are not the pretraining objective, and the codes are not given clinical labels beforehand. The default network is the implicit-mask model (E0).

The external codebook has 256 day types and stays frozen. The six HDO LDA topics are fitted afterwards on HDO and do not come from this corpus.

## Training corpus

The corpus used to train the frozen VQ-VAE comprises eight programmes: Suicide prevention, Eating disorders, Prevention of cognitive impairment, Depression / anxiety disorders, Cancer patients, Bipolar disorder, HIV and Cognitive impairment follow-up. Counts follow `cohort_followup_summary_aggregated.xlsx`. Summing the eight Ns gives **5,533** because one participant appears in two programmes (Suicide prevention and Eating disorders); unique participants in the extract are 5,532 by `user_uid` (5,530 by `user`). That double assignment is left as reported.

| Cohort – Clinical Program | Number of patients | Period | Median follow-up (days) |
| --- | ---: | --- | ---: |
| Suicide prevention | 2,555 | 2016 – 2024 | 129 |
| Eating disorders | 2,464 | 2020 – 2024 | 164 |
| Prevention of cognitive impairment | 182 | 2023 – 2024 | 19 |
| Depression / Anxiety disorders | 149 | 2022 – 2024 | 126 |
| Cancer patients | 93 | 2021 – 2024 | 95 |
| Bipolar disorder | 51 | 2019 – 2024 | 146 |
| HIV | 24 | 2022 – 2024 | 356 |
| Cognitive impairment follow-up | 15 | 2023 – 2024 | 205 |

## Labels and overlap

The partitions used for the fit contain the ten signal columns: sleep onset, distance, time at home, sleep duration, walking, app use, places, steps, weekend and practiced sport. Other reported variables that are used as labels in other downstream tasks (emotions, clinical scales…) are not part of this pretraining.

The eB2 Cancer patients programme (N = 93 in the table) is part of this training corpus and is not the CNIO/HDO study. Identifier overlap with HDO is zero (175 HDO participants, 48 VAL-SET candidates, and 42 VAL-SET participants with a daily file).
