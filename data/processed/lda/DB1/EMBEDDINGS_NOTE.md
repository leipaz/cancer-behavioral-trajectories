# DB1 user embeddings

Canonical file for stability / VAL-2 / alarm-side LDA: `user_embeddings.csv`
(same content as legacy `data/processed/lda/user_embeddings_from_pkl.csv`).

Built from the DB1-reconciled VQ-VAE profiles (`profiles_checked_DB1_a0` / span_real a0, n=30).
`data/revision/user_embeddings_checked_DB1_a0.csv` differs in 13 patient series; do not swap
without re-running stability and VAL-2.
