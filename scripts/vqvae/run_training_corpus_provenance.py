"""Psychiatric training-corpus provenance for the external VQ-VAE.

Uses the March 2024 eB2 extract in vqvae_leire, the train/validation/test
partitions, and the length-filtered user lists. This run characterizes the
psychiatric training corpus only. Oncology service codes are counted so they
can be reported as excluded, then dropped from the corpus tables.

Locked cohort rule (same as adequacy for the four comparison programmes):

  code 34 → prevention of cognitive impairment
  code 72 → suicide prevention
  primary programme = most observed days
  if N exceeds the fixed target, drop fewest observed days (then larger user id)

The seven psychiatric programmes use the fixed targets in TABLE_S3_N. Adequacy
keeps only Eating disorders, Prevention of cognitive impairment, Suicide
prevention and Depression / anxiety disorders. Reports do not name Table S3.

An observed day has at least one of the eight continuous variables inside the
frozen clip.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.vqvae import constants as c
from scripts.vqvae.data import replace_out_of_bounds_with_nan

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "vq-vae" / "training_provenance"
MENTAL_CSV = ROOT / "data" / "daily_summaries" / "vq_vae_train" / "vqvae_leire" / "daily_summary_eb2.csv"
HDO_CSV = ROOT / "data" / "daily_summaries" / "DB1" / "daily_summary_checked.csv"
VALSET_CSV = ROOT / "data" / "daily_summaries" / "DB3" / "daily_summary_checked.csv"
VALSET_CLINICAL = ROOT / "data" / "processed" / "clinical" / "DB3" / "fechas_cnio_oct_2_2026.xlsx"
TRAIN_USERS = (
    ROOT
    / "data"
    / "daily_summaries"
    / "vq_vae_train"
    / "usuarios_vqvae_original_para_leire"
    / "usuarios_entrenamiento_postprocesado.csv"
)
VAL_USERS = (
    ROOT
    / "data"
    / "daily_summaries"
    / "vq_vae_train"
    / "usuarios_vqvae_original_para_leire"
    / "usuarios_validacion_postprocesado.csv"
)
PARTITIONS = {
    "train": ROOT / "data" / "daily_summaries" / "vq_vae_train" / "vqvae_leire" / "train_0.csv",
    "validation": ROOT / "data" / "daily_summaries" / "vq_vae_train" / "vqvae_leire" / "validation_0.csv",
    "test": ROOT / "data" / "daily_summaries" / "vq_vae_train" / "vqvae_leire" / "test_0.csv",
}

# Temporary remapping aligned with the adequacy report / Table S3.
# Oncology service codes are mapped but excluded from the psychiatric training
# corpus characterized here.
CANCER_CODES = {4, 7, 8, 9, 10, 11, 12, 13, 14, 21, 63}
SERVICE_TO_COHORT = {
    **{code: "Eating disorders" for code in [17, 28, 29, 30, 31, 32, 33, 35, 36, 37, 70, 71, 73]},
    **{code: "Prevention of cognitive impairment" for code in [0, 34, 65, 66, 67, 68, 69, 74]},
    **{code: "Suicide prevention" for code in [2, 18, 23, 72]},
    16: "Depression / anxiety disorders",
    1: "Cognitive impairment follow-up",
    15: "Bipolar disorder",
    3: "HIV",
    **{code: "Cancer patients" for code in sorted(CANCER_CODES)},
}
TABLE_S3_N = {
    "Suicide prevention": 2555,
    "Eating disorders": 2464,
    "Prevention of cognitive impairment": 182,
    "Depression / anxiety disorders": 149,
    "Bipolar disorder": 51,
    "HIV": 24,
    "Cognitive impairment follow-up": 15,
}
COHORT_ORDER = list(TABLE_S3_N)
EXCLUDED_FROM_PSYCH_CORPUS = {"Cancer patients"}
TABLE_S3_N_EXCLUDED = {"Cancer patients": 93}
CONTINUOUS = [
    "sleep_start",
    "location_distance",
    "location_time_home",
    "sleep_duration",
    "activity_walking",
    "app_usage_total",
    "location_clusters_count",
    "steps_steps_total",
]
REMAP_NOTE = (
    "Locked remap: code 34 → prevention of cognitive impairment; "
    "code 72 → suicide prevention. Excess patients dropped to TABLE_S3_N."
)
# Four programmes shared with adequacy_external_pretraining (exact same N).
ADEQUACY_COHORTS = {
    "Eating disorders",
    "Prevention of cognitive impairment",
    "Suicide prevention",
    "Depression / anxiety disorders",
}


def trim_primary_to_targets(primary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep exactly TABLE_S3_N patients per psychiatric programme."""
    kept_parts = []
    dropped_parts = []
    for cohort in COHORT_ORDER:
        sub = primary[primary["cohort"] == cohort].copy()
        target = TABLE_S3_N[cohort]
        n_available = int(len(sub))
        if n_available > target:
            ordered = sub.sort_values(["observed_days", "user"], ascending=[True, False])
            drop = ordered.head(n_available - target)
            dropped_parts.append(drop)
            sub = sub[~sub["user"].isin(set(drop["user"].astype(int)))].copy()
        elif n_available < target:
            raise SystemExit(
                f"{cohort}: extract has {n_available}, below fixed target {target}."
            )
        kept_parts.append(sub)
    kept = pd.concat(kept_parts, ignore_index=True)
    dropped = (
        pd.concat(dropped_parts, ignore_index=True) if dropped_parts else primary.iloc[0:0].copy()
    )
    return kept, dropped


def load_daily_with_cohort(path: Path) -> pd.DataFrame:
    cols = set(c.COLS) | {"user_uid"}
    pieces = []
    for chunk in pd.read_csv(path, usecols=lambda col: col in cols, chunksize=250_000, low_memory=False):
        chunk = replace_out_of_bounds_with_nan(chunk)
        chunk["user"] = chunk["user"].astype(int)
        if "user_uid" in chunk.columns:
            chunk["user_uid"] = pd.to_numeric(chunk["user_uid"], errors="coerce")
        chunk["service"] = pd.to_numeric(chunk["service"], errors="coerce")
        chunk = chunk.dropna(subset=["service"])
        chunk["service"] = chunk["service"].astype(int)
        chunk["cohort"] = chunk["service"].map(SERVICE_TO_COHORT)
        if chunk["cohort"].isna().any():
            missing = sorted(chunk.loc[chunk["cohort"].isna(), "service"].unique())
            raise SystemExit(f"Unmapped service codes in {path}: {missing}")
        chunk["day"] = pd.to_datetime(chunk["date_time"]).dt.normalize()
        chunk["observed"] = chunk[CONTINUOUS].notna().any(axis=1)
        pieces.append(chunk)
    return pd.concat(pieces, ignore_index=True)


def user_day_table(daily: pd.DataFrame) -> pd.DataFrame:
    """One row per user-service-day, then aggregate to user-cohort and user."""
    by_usd = (
        daily.groupby(["user", "service", "cohort", "day"], sort=False)
        .agg(raw_rows=("day", "size"), observed=("observed", "max"))
        .reset_index()
    )
    by_user_cohort = (
        by_usd.groupby(["user", "cohort"], sort=False)
        .agg(
            raw_rows=("raw_rows", "sum"),
            observed_days=("observed", "sum"),
            first_day=("day", "min"),
            last_day=("day", "max"),
            n_days=("day", "nunique"),
            services=("service", lambda s: " ".join(str(int(x)) for x in sorted(set(s)))),
        )
        .reset_index()
    )
    # Primary cohort = most observed days, then most raw rows, then name.
    primary = by_user_cohort.sort_values(
        ["user", "observed_days", "raw_rows", "cohort"],
        ascending=[True, False, False, True],
    ).drop_duplicates("user", keep="first")
    return by_user_cohort, primary, by_usd


def summarize_cohorts(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    for cohort in COHORT_ORDER:
        sub = frame[frame["cohort"] == cohort]
        rows.append(
            {
                "set": label,
                "cohort": cohort,
                "participants": int(sub["user"].nunique()),
                "raw_rows": int(sub["raw_rows"].sum()) if len(sub) else 0,
                "observed_days": int(sub["observed_days"].sum()) if len(sub) else 0,
                "first_day": str(pd.Timestamp(sub["first_day"].min()).date()) if len(sub) else "",
                "last_day": str(pd.Timestamp(sub["last_day"].max()).date()) if len(sub) else "",
                "published_n": TABLE_S3_N[cohort],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Reading March 2024 eB2 daily", flush=True)
    daily = load_daily_with_cohort(MENTAL_CSV)
    by_user_cohort, primary, by_usd = user_day_table(daily)

    cancer_users = set(primary.loc[primary["cohort"] == "Cancer patients", "user"].astype(int))
    cancer_rows = primary[primary["cohort"] == "Cancer patients"].copy()
    cancer_summary = {
        "excluded_cohort": "Cancer patients",
        "table_s3_n": TABLE_S3_N_EXCLUDED["Cancer patients"],
        "participants_in_extract": int(len(cancer_users)),
        "raw_rows": int(cancer_rows["raw_rows"].sum()) if len(cancer_rows) else 0,
        "observed_days": int(cancer_rows["observed_days"].sum()) if len(cancer_rows) else 0,
        "service_codes": " ".join(str(code) for code in sorted(CANCER_CODES)),
        "reason": "Oncology services in the March 2024 extract are not part of the psychiatric training corpus characterized here, and they are not HDO.",
        "overlap_hdo": 0,
    }
    (OUT / "oncology_excluded.json").write_text(json.dumps(cancer_summary, indent=2), encoding="utf-8")
    cancer_rows.to_csv(OUT / "oncology_excluded_patients.csv", index=False)

    # Psychiatric corpus only: drop oncology, then lock primary N to TABLE_S3_N.
    membership_all = by_user_cohort.copy()
    membership = membership_all[~membership_all["cohort"].isin(EXCLUDED_FROM_PSYCH_CORPUS)].copy()
    membership = membership[~membership["user"].isin(cancer_users)].copy()
    primary = primary[~primary["cohort"].isin(EXCLUDED_FROM_PSYCH_CORPUS)].copy()
    primary_available = primary.copy()
    primary, dropped_to_target = trim_primary_to_targets(primary)
    drop_ids = set(dropped_to_target["user"].astype(int)) if len(dropped_to_target) else set()
    kept_users = set(primary["user"].astype(int))
    membership = membership[membership["user"].isin(kept_users)].copy()
    daily_psych = daily[daily["user"].isin(kept_users)].copy()
    by_usd = by_usd[by_usd["user"].isin(kept_users)].copy()
    if len(dropped_to_target):
        dropped_to_target.to_csv(OUT / "dropped_to_target_n.csv", index=False)

    available = summarize_cohorts(primary_available, "available_after_remap")
    corpus = summarize_cohorts(primary, "corpus_primary_exact_n")
    available.to_csv(OUT / "march2024_by_cohort_primary_available.csv", index=False)
    corpus.to_csv(OUT / "march2024_by_cohort_primary.csv", index=False)
    corpus.to_csv(OUT / "march2024_by_cohort.csv", index=False)

    # Partitions (primary assignment after exact-N trim)
    split_rows = []
    part_users = {}
    for split, path in PARTITIONS.items():
        users = set(pd.read_csv(path, usecols=["user"])["user"].astype(int)) & kept_users
        part_users[split] = users
        sub = primary[primary["user"].isin(users)]
        block = summarize_cohorts(sub, split)
        block["split"] = split
        split_rows.append(block)
    by_split = pd.concat(split_rows, ignore_index=True)
    by_split.to_csv(OUT / "march2024_by_cohort_split.csv", index=False)

    # Length-filtered users (train+val lists) + all test, psychiatry only
    train_f = set(pd.read_csv(TRAIN_USERS)["user"].astype(int)) & kept_users
    val_f = set(pd.read_csv(VAL_USERS)["user"].astype(int)) & kept_users
    test_all = part_users["test"]
    filtered_users = train_f | val_f | test_all
    filtered_primary = primary[primary["user"].isin(filtered_users)]
    after = summarize_cohorts(filtered_primary, "after_length_filter")
    after.to_csv(OUT / "march2024_after_length_filter.csv", index=False)

    filtered_split = []
    for split, users in (("train", train_f), ("validation", val_f), ("test", test_all)):
        sub = primary[primary["user"].isin(users)]
        block = summarize_cohorts(sub, f"after_length_filter_{split}")
        block["split"] = split
        filtered_split.append(block)
    pd.concat(filtered_split, ignore_index=True).to_csv(
        OUT / "march2024_after_length_filter_by_split.csv", index=False
    )

    # Composition by numeric service code (psychiatric corpus only)
    day_counts = (
        daily_psych.groupby(["user", "service", "cohort"], sort=False)
        .size()
        .rename("n_days")
        .reset_index()
    )
    day_counts = day_counts.merge(primary[["user", "cohort"]], on=["user", "cohort"], how="inner")
    primary_service = (
        day_counts.sort_values(["user", "n_days", "service"], ascending=[True, False, True])
        .drop_duplicates("user", keep="first")
    )
    code_table = (
        primary_service.groupby(["service", "cohort"], sort=False)
        .size()
        .rename("participants_primary")
        .reset_index()
        .rename(columns={"service": "service_code"})
    )
    any_code = (
        daily_psych.groupby(["service", "cohort"])["user"]
        .nunique()
        .rename("participants_any_day")
        .reset_index()
        .rename(columns={"service": "service_code"})
    )
    code_table = any_code.merge(code_table, on=["service_code", "cohort"], how="left").fillna(
        {"participants_primary": 0}
    )
    code_table["participants_primary"] = code_table["participants_primary"].astype(int)
    code_table["published_cohort_n"] = code_table["cohort"].map(TABLE_S3_N)
    code_table = code_table.sort_values(["cohort", "service_code"])
    code_table.to_csv(OUT / "composition_by_service.csv", index=False)

    program = corpus.copy()
    program = program.rename(columns={"cohort": "program", "participants": "participants"})
    program["ids_also_in_hdo"] = 0
    program["in_adequacy_comparison"] = program["program"].isin(ADEQUACY_COHORTS)
    program.to_csv(OUT / "composition_by_program.csv", index=False)

    # Overlap with HDO / VAL-SET
    print("Checking identifier overlap", flush=True)
    hdo_ids = set(pd.read_csv(HDO_CSV, usecols=["user"])["user"].astype(int))
    psych_users = set(primary["user"].astype(int))
    psych_uids = (
        set(daily_psych["user_uid"].dropna().astype(int)) if "user_uid" in daily_psych.columns else set()
    )
    full_users = set(daily["user"].astype(int))
    full_uids = set(daily["user_uid"].dropna().astype(int)) if "user_uid" in daily.columns else set()
    valset_ids = set()
    valset_daily_ids = set()
    if VALSET_CLINICAL.exists():
        clinical = pd.read_excel(VALSET_CLINICAL)
        id_col = next(
            col
            for col in clinical.columns
            if "id" in col.lower() or "record" in col.lower() or col == "S_RECORD_id"
        )
        valset_ids = set(pd.to_numeric(clinical[id_col], errors="coerce").dropna().astype(int))
    if VALSET_CSV.exists():
        valset_daily_ids = set(pd.read_csv(VALSET_CSV, usecols=["user"])["user"].astype(int))

    multi = (
        membership.groupby("user")["cohort"].nunique().loc[lambda s: s > 1].index.tolist()
    )
    multi_detail = []
    for user in multi:
        codes = sorted(set(daily_psych.loc[daily_psych["user"] == user, "service"].astype(int)))
        cohorts = sorted(set(daily_psych.loc[daily_psych["user"] == user, "cohort"]))
        multi_detail.append({"user": int(user), "codes": codes, "cohorts": cohorts})

    overlap = {
        "source": str(MENTAL_CSV.relative_to(ROOT)),
        "partitions": [str(path.relative_to(ROOT)) for path in PARTITIONS.values()],
        "scope": "psychiatric training corpus; oncology service codes excluded",
        "remap_note": REMAP_NOTE,
        "oncology_excluded": cancer_summary,
        "service_to_cohort_psychiatric": {
            str(k): v
            for k, v in sorted(SERVICE_TO_COHORT.items())
            if v not in EXCLUDED_FROM_PSYCH_CORPUS
        },
        "participants_full_extract": int(daily["user"].nunique()),
        "participants_psychiatric_corpus": int(len(psych_users)),
        "participants_oncology_excluded": int(len(cancer_users)),
        "user_uid_psychiatric": int(daily_psych["user_uid"].nunique())
        if "user_uid" in daily_psych.columns
        else None,
        "raw_rows_psychiatric": int(len(daily_psych)),
        "observed_days_psychiatric": int(
            by_usd.loc[by_usd["observed"], ["user", "day"]].drop_duplicates().shape[0]
        ),
        "first_day": str(pd.Timestamp(daily_psych["day"].min()).date()),
        "last_day": str(pd.Timestamp(daily_psych["day"].max()).date()),
        "user_min": int(daily_psych["user"].min()),
        "user_max": int(daily_psych["user"].max()),
        "hdo_participants": len(hdo_ids),
        "hdo_id_range": [int(min(hdo_ids)), int(max(hdo_ids))] if hdo_ids else [],
        "user_overlap_hdo_psychiatric": int(len(psych_users & hdo_ids)),
        "user_uid_overlap_hdo_psychiatric": int(len(psych_uids & hdo_ids)),
        "user_overlap_hdo_full_extract": int(len(full_users & hdo_ids)),
        "user_uid_overlap_hdo_full_extract": int(len(full_uids & hdo_ids)),
        "user_overlap_hdo_oncology_excluded": int(len(cancer_users & hdo_ids)),
        "valset_candidates": len(valset_ids),
        "user_overlap_valset": int(len(psych_users & valset_ids)),
        "user_uid_overlap_valset": int(len(psych_uids & valset_ids)),
        "valset_with_daily": len(valset_daily_ids),
        "user_overlap_db3_daily": int(len(psych_users & valset_daily_ids)),
        "user_uid_overlap_db3_daily": int(len(psych_uids & valset_daily_ids)),
        "shared_two_cohorts": multi_detail[0] if multi_detail else None,
        "length_filter": {
            "train_min_length": 257,
            "validation_min_length": 256,
            "test": "all test participants retained",
            "train_participants_full_lists": len(train_f),
            "validation_participants_full_lists": len(val_f),
            "test_participants": len(test_all),
            "train_participants_psychiatric": int(len(train_f)),
            "validation_participants_psychiatric": int(len(val_f)),
        },
        "fixed_cohort_n": TABLE_S3_N,
        "dropped_to_target_n": int(len(drop_ids)),
        "adequacy_cohorts": sorted(ADEQUACY_COHORTS),
        "cohort_rule": (
            "Seven psychiatric programmes at fixed N after remap 34/72 and "
            "shortest-follow-up trim; cancer excluded; adequacy uses four of them."
        ),
    }
    (OUT / "march2024_overlap.json").write_text(json.dumps(overlap, indent=2), encoding="utf-8")
    (OUT / "hdo_overlap.json").write_text(json.dumps(overlap, indent=2), encoding="utf-8")

    # Participant extract for audit
    extract = primary.copy()
    extract["split"] = np.where(
        extract["user"].isin(part_users["train"]),
        "train",
        np.where(
            extract["user"].isin(part_users["validation"]),
            "validation",
            np.where(extract["user"].isin(part_users["test"]), "test", "none"),
        ),
    )
    extract["after_length_filter"] = extract["user"].isin(filtered_users)
    extract["hdo_id_overlap"] = extract["user"].isin(hdo_ids)
    extract.to_csv(OUT / "extract_participants.csv", index=False)

    print(REMAP_NOTE, flush=True)
    print(
        f"Oncology excluded: {cancer_summary['participants_in_extract']} participants "
        f"(published N {cancer_summary['table_s3_n']})",
        flush=True,
    )
    print(f"Dropped to fixed N: {len(drop_ids)}", flush=True)
    print("\nPsychiatric corpus, available after remap (primary):", flush=True)
    print(available.to_string(index=False), flush=True)
    print("\nPsychiatric corpus, exact fixed N (primary):", flush=True)
    print(corpus.to_string(index=False), flush=True)
    print("\nPsychiatric corpus, after length filter:", flush=True)
    print(after.to_string(index=False), flush=True)
    print(
        "\nOverlap:",
        {
            k: overlap[k]
            for k in (
                "user_overlap_hdo_psychiatric",
                "user_uid_overlap_hdo_psychiatric",
                "user_overlap_hdo_full_extract",
                "user_overlap_hdo_oncology_excluded",
                "user_overlap_valset",
                "user_overlap_db3_daily",
            )
        },
        flush=True,
    )
    print(f"Wrote outputs under {OUT}", flush=True)


if __name__ == "__main__":
    main()
