#!/usr/bin/env python3
"""F/U cluster profiles vs LDA topics, and a light missingness probe for k-means-only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/vqvae"))
sys.path.insert(0, str(ROOT / "scripts/03_analysis/lda"))
sys.path.insert(0, str(ROOT / "scripts/03_analysis/alarm"))

from digital_followup import HORIZON_DAYS, label_landmark  # noqa: E402
from run_hdo_only_kmeans import (  # noqa: E402
    K,
    N_INNER,
    N_OUTER,
    N_REPEATS,
    SAP_ROOT,
    VARIABLES,
    _fit_kmeans,
    _scale,
    build_days,
    load_clinical,
    load_partitions,
    sap_landmark_pairs,
)
from run_val2_blocks import block_spans  # noqa: E402
from run_val2_fu import assign_labels, topic_summary, youden_cut  # noqa: E402

OUT = ROOT / "results/vq-vae/training_provenance/hdo_only_training"
KM_ROOT = ROOT / "results/vq-vae/training_provenance/hdo_only"
USE_LOG1P = True
SEEDS_MASK = [101, 102, 103]
MASK_LEVELS = [0.10, 0.30, 0.50]


def _fu_gap(frame: pd.DataFrame) -> float | None:
    labelled = frame[frame["etiqueta"].isin(["F", "U"])]
    if labelled["etiqueta"].nunique() < 2:
        return None
    f = labelled.loc[labelled["etiqueta"] == "F", "pfs_365"].astype(float)
    u = labelled.loc[labelled["etiqueta"] == "U", "pfs_365"].astype(float)
    if f.isna().all() or u.isna().all():
        return None
    return float(f.mean() - u.mean())


def summarize_labelling() -> pd.DataFrame:
    rows = []
    for arm, root, pattern, model_col in (
        ("kmeans_only", KM_ROOT, "rep_*/fu/km_por_cluster.csv", "topic"),
        ("external_lda", SAP_ROOT, "rep_*/alarma/fu/km_por_topic.csv", "topic"),
    ):
        for path in sorted(root.glob(pattern)):
            repeat = int(path.parts[-3].split("_")[1] if "rep_" in path.parts[-3] else path.parts[-4].split("_")[1])
            # sap path: rep_XX/alarma/fu/... -> parts[-4]; km: rep_XX/fu/... -> parts[-3]
            for part in path.parts:
                if part.startswith("rep_"):
                    repeat = int(part.split("_")[1])
            df = pd.read_csv(path)
            df["etiqueta"] = df["etiqueta"].fillna("").astype(str)
            refits = df[df["inner_fold"].astype(str).eq("refit")]
            for outer, sub in refits.groupby("outer_fold"):
                labelled = bool(sub["etiqueta"].isin(["F", "U"]).all() and len(sub) == 6)
                gap = _fu_gap(sub) if labelled else None
                rows.append(
                    {
                        "arm": arm,
                        "repeat": repeat,
                        "outer_fold": int(outer),
                        "labelled": labelled,
                        "criterio": str(sub["criterio"].iloc[0]) if "criterio" in sub.columns else "",
                        "pfs_gap_F_minus_U": gap,
                        "mean_pfs_F": float(sub.loc[sub["etiqueta"] == "F", "pfs_365"].mean()) if labelled else np.nan,
                        "mean_pfs_U": float(sub.loc[sub["etiqueta"] == "U", "pfs_365"].mean()) if labelled else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def feature_profiles(days: dict, partitions: dict, seeds: pd.DataFrame, clinical: pd.DataFrame) -> pd.DataFrame:
    """Mean clipped features of days assigned to F vs U clusters, labelled outer refits only."""
    rows = []
    for repeat in range(N_REPEATS):
        seed = int(seeds.loc[seeds["repeat"] == repeat, "lda_seed"].iloc[0])
        part = partitions[repeat]
        labels_table = pd.read_csv(KM_ROOT / f"rep_{repeat:02d}" / "fu" / "km_por_cluster.csv")
        for outer in range(N_OUTER):
            refit = labels_table[
                (labels_table["outer_fold"] == outer) & (labels_table["inner_fold"].astype(str).eq("refit"))
            ]
            if not refit["etiqueta"].isin(["F", "U"]).all() or refit["etiqueta"].isna().any():
                continue
            mapping = {int(r.topic): r.etiqueta for r in refit.itertuples()}
            train_ids = part.loc[(part["outer_fold"] == outer) & (part["side"] == "train"), "id"].to_numpy(int)
            row_mask = np.isin(days["user"], train_ids)
            scaled, center, scale = _scale(days["X"], row_mask)
            model = _fit_kmeans(scaled, row_mask, seed)
            pred = model.predict(scaled[row_mask])
            X = days["X"][row_mask]
            for fu in ("F", "U"):
                clusters = [c for c, lab in mapping.items() if lab == fu]
                take = np.isin(pred, clusters)
                if not take.any():
                    continue
                means = np.nanmean(X[take], axis=0)
                rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": outer,
                        "label": fu,
                        "n_days": int(take.sum()),
                        "n_clusters": len(clusters),
                        **{f"mean_{name}": float(means[j]) for j, name in enumerate(VARIABLES)},
                    }
                )
            # separation in scaled space between F and U day clouds
            f_idx = np.isin(pred, [c for c, lab in mapping.items() if lab == "F"])
            u_idx = np.isin(pred, [c for c, lab in mapping.items() if lab == "U"])
            if f_idx.any() and u_idx.any():
                f_mu = np.nanmean(scaled[row_mask][f_idx], axis=0)
                u_mu = np.nanmean(scaled[row_mask][u_idx], axis=0)
                rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": outer,
                        "label": "SEPARATION",
                        "n_days": int(f_idx.sum() + u_idx.sum()),
                        "n_clusters": 6,
                        "euclidean_F_U_scaled": float(np.linalg.norm(f_mu - u_mu)),
                        **{f"mean_{name}": np.nan for name in VARIABLES},
                    }
                )
        print(f"profiles repeat {repeat}", flush=True)
    return pd.DataFrame(rows)


def _patient_blocks(labels: np.ndarray, mapping: dict[int, str] | None) -> list[float]:
    if mapping is None:
        return []
    u_ids = [c for c, lab in mapping.items() if lab == "U"]
    out = []
    for a, b in block_spans(len(labels)):
        window = labels[a:b]
        counts = np.bincount(window, minlength=K).astype(float)
        props = counts / counts.sum()
        out.append(float(props[u_ids].sum()) if u_ids else 0.0)
    return out


def _scores_for_ids(
    ids: np.ndarray,
    labels: np.ndarray,
    slices: dict,
    mapping: dict[int, str] | None,
    clinical: pd.DataFrame,
    pairs: set[tuple[int, int]],
) -> pd.DataFrame:
    rows = []
    for pid in ids:
        start, end = slices[int(pid)]
        pufs = _patient_blocks(labels[start:end], mapping)
        if len(pufs) < 3:
            continue
        t_digital = float(clinical.loc[int(pid), "Tiempo_obs_digital"])
        event = int(clinical.loc[int(pid), "Evento_DB1"])
        for i in range(2, len(pufs)):
            block = i + 1
            if (int(pid), block) not in pairs:
                continue
            day = float(block) * 30.0
            score = float(pufs[i - 2] + pufs[i - 1] + pufs[i])
            outcome = label_landmark(day, t_digital, event, HORIZON_DAYS)
            if outcome not in {"0", "1"}:
                continue
            rows.append({"id": int(pid), "block": block, "score": score, "outcome": int(outcome)})
    return pd.DataFrame(rows)


def _mask_days(values: np.ndarray, users: np.ndarray, rate: float, seed: int, consecutive: bool) -> np.ndarray:
    """Return a copy with whole days set to NaN at the given rate (per patient)."""
    out = values.copy()
    rng = np.random.default_rng(seed)
    for uid in np.unique(users):
        idx = np.flatnonzero(users == uid)
        n = len(idx)
        k = int(round(rate * n))
        if k <= 0:
            continue
        if consecutive and n >= k:
            start = int(rng.integers(0, n - k + 1))
            pick = idx[start : start + k]
        else:
            pick = rng.choice(idx, size=min(k, n), replace=False)
        out[pick] = np.nan
    return out


def missingness_probe(
    days: dict,
    partitions: dict,
    seeds: pd.DataFrame,
    clinical: pd.DataFrame,
    pairs: set[tuple[int, int]],
) -> pd.DataFrame:
    rows = []
    for repeat in range(N_REPEATS):
        seed = int(seeds.loc[seeds["repeat"] == repeat, "lda_seed"].iloc[0])
        part = partitions[repeat]
        labels_table = pd.read_csv(KM_ROOT / f"rep_{repeat:02d}" / "fu" / "km_por_cluster.csv")
        for outer in range(N_OUTER):
            refit = labels_table[
                (labels_table["outer_fold"] == outer) & (labels_table["inner_fold"].astype(str).eq("refit"))
            ]
            if not (refit["etiqueta"].isin(["F", "U"]).all() and refit["etiqueta"].notna().all()):
                continue
            mapping = {int(r.topic): r.etiqueta for r in refit.itertuples()}
            train_ids = part.loc[(part["outer_fold"] == outer) & (part["side"] == "train"), "id"].to_numpy(int)
            test_ids = part.loc[(part["outer_fold"] == outer) & (part["side"] == "external"), "id"].to_numpy(int)
            # held-out for cut: use inner held patterns — approximate with stored threshold via recompute on held
            # Fit on clean train days
            row_mask = np.isin(days["user"], train_ids)
            scaled, center, scale = _scale(days["X"], row_mask)
            model = _fit_kmeans(scaled, row_mask, seed)
            # Youden from inner held-out of this outer (average over inners that are labelled)
            held_scores = []
            for inner in range(N_INNER):
                fit_ids = part.loc[
                    (part["outer_fold"] == outer) & (part["side"] == "train") & (part["inner_fold"] != inner),
                    "id",
                ].to_numpy(int)
                held_ids = part.loc[
                    (part["outer_fold"] == outer) & (part["side"] == "train") & (part["inner_fold"] == inner),
                    "id",
                ].to_numpy(int)
                inner_tab = labels_table[
                    (labels_table["outer_fold"] == outer) & (labels_table["inner_fold"].astype(str).eq(str(inner)))
                ]
                if not (inner_tab["etiqueta"].isin(["F", "U"]).all() and inner_tab["etiqueta"].notna().all()):
                    continue
                map_i = {int(r.topic): r.etiqueta for r in inner_tab.itertuples()}
                rm = np.isin(days["user"], fit_ids)
                sc, c0, s0 = _scale(days["X"], rm)
                m_i = _fit_kmeans(sc, rm, seed)
                lab_all = m_i.predict(np.where(np.isfinite((days["X"] - c0) / s0), (days["X"] - c0) / s0, 0.0))
                hs = _scores_for_ids(held_ids, lab_all, days["slices"], map_i, clinical, pairs)
                if len(hs):
                    held_scores.append(hs)
            if not held_scores:
                # fall back: cut on train external of clean refit scores of test? skip
                continue
            held = pd.concat(held_scores, ignore_index=True)
            cut = youden_cut(held["score"].to_numpy(float), held["outcome"].to_numpy(int))
            if cut is None:
                continue
            threshold = float(cut["threshold"])

            def eval_matrix(matrix: np.ndarray, tag: str, mask_seed: int | None = None) -> None:
                scaled_m = (matrix - center) / scale
                scaled_m = np.where(np.isfinite(scaled_m), scaled_m, 0.0)
                labels = model.predict(scaled_m)
                scores = _scores_for_ids(test_ids, labels, days["slices"], mapping, clinical, pairs)
                if len(scores) < 10 or scores["outcome"].nunique() < 2:
                    return
                auroc = float(roc_auc_score(scores["outcome"], scores["score"]))
                alarm = scores["score"] >= threshold
                tp = int(((scores["outcome"] == 1) & alarm).sum())
                fn = int(((scores["outcome"] == 1) & ~alarm).sum())
                fp = int(((scores["outcome"] == 0) & alarm).sum())
                tn = int(((scores["outcome"] == 0) & ~alarm).sum())
                rows.append(
                    {
                        "repeat": repeat,
                        "outer_fold": outer,
                        "scenario": tag,
                        "mask_seed": mask_seed if mask_seed is not None else -1,
                        "n_landmarks": len(scores),
                        "AUROC": auroc,
                        "sensitivity": tp / (tp + fn) if (tp + fn) else np.nan,
                        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
                        "threshold": threshold,
                    }
                )

            eval_matrix(days["X"], "baseline")
            for rate in MASK_LEVELS:
                for ms in SEEDS_MASK:
                    masked = _mask_days(days["X"], days["user"], rate, ms + 1000 * outer + 17 * repeat, consecutive=False)
                    eval_matrix(masked, f"days_plus_{int(rate*100)}", ms)
                    masked_c = _mask_days(
                        days["X"], days["user"], rate, ms + 2000 * outer + 17 * repeat, consecutive=True
                    )
                    eval_matrix(masked_c, f"consecutive_plus_{int(rate*100)}", ms)
            print(f"missingness repeat {repeat} outer {outer}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    global KM_ROOT, USE_LOG1P
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-log1p",
        action="store_true",
        help="Use hdo_only_nolog1p fits and rebuild the day matrix without log1p.",
    )
    args = parser.parse_args()
    USE_LOG1P = not args.no_log1p
    if args.no_log1p:
        KM_ROOT = ROOT / "results/vq-vae/training_provenance/hdo_only_nolog1p"

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Labelling / PFS-gap summary (KM_ROOT={KM_ROOT}, log1p={USE_LOG1P})", flush=True)
    labelling = summarize_labelling()
    labelling.to_csv(OUT / "fu_labelling_by_outer.csv", index=False)
    summary = (
        labelling.groupby("arm")
        .agg(
            n_outers=("labelled", "size"),
            n_labelled=("labelled", "sum"),
            label_rate=("labelled", "mean"),
            mean_pfs_gap=("pfs_gap_F_minus_U", "mean"),
            median_pfs_gap=("pfs_gap_F_minus_U", "median"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "fu_labelling_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)

    print("Building days for feature profiles + missingness", flush=True)
    days = build_days(use_log1p=USE_LOG1P)
    seeds, partitions = load_partitions()
    clinical = load_clinical()
    pairs = sap_landmark_pairs()

    print("Feature profiles F vs U", flush=True)
    profiles = feature_profiles(days, partitions, seeds, clinical)
    profiles.to_csv(OUT / "fu_feature_profiles_kmeans.csv", index=False)
    sep = profiles[profiles["label"] == "SEPARATION"]["euclidean_F_U_scaled"]
    print(f"scaled F-U separation: mean {sep.mean():.3f} over {len(sep)} labelled outers", flush=True)

    # LDA side: PFS gap only (topics are not in the same 8-D space without decoding)
    lda_gap = labelling[labelling["arm"] == "external_lda"]
    km_gap = labelling[labelling["arm"] == "kmeans_only"]
    compare = {
        "use_log1p": USE_LOG1P,
        "km_root": str(KM_ROOT.relative_to(ROOT)),
        "external_lda": {
            "outers": int(len(lda_gap)),
            "labelled": int(lda_gap["labelled"].sum()),
            "label_rate": float(lda_gap["labelled"].mean()),
            "mean_pfs_gap_F_minus_U_labelled": float(lda_gap.loc[lda_gap["labelled"], "pfs_gap_F_minus_U"].mean()),
        },
        "kmeans_only": {
            "outers": int(len(km_gap)),
            "labelled": int(km_gap["labelled"].sum()),
            "label_rate": float(km_gap["labelled"].mean()),
            "mean_pfs_gap_F_minus_U_labelled": float(km_gap.loc[km_gap["labelled"], "pfs_gap_F_minus_U"].mean()),
            "mean_euclidean_F_U_scaled": float(sep.mean()) if len(sep) else None,
        },
        "note": (
            "LDA topics are sequences of VQ codes, not points in the 8-D daily space; "
            "feature profiles are reported for k-means clusters. Association quality is compared via "
            "3/3 label success and the PFS gap between F and U states."
        ),
    }
    (OUT / "fu_association_compare.json").write_text(json.dumps(compare, indent=2), encoding="utf-8")

    print("Missingness probe", flush=True)
    miss = missingness_probe(days, partitions, seeds, clinical, pairs)
    miss.to_csv(OUT / "missingness_probe_by_fold.csv", index=False)
    base = miss[miss["scenario"] == "baseline"].groupby(["repeat", "outer_fold"])["AUROC"].mean()
    miss = miss.merge(base.rename("AUROC_baseline"), on=["repeat", "outer_fold"], how="left")
    miss["delta_AUROC"] = miss["AUROC"] - miss["AUROC_baseline"]
    agg = (
        miss.groupby("scenario")
        .agg(
            n=("AUROC", "size"),
            AUROC_mean=("AUROC", "mean"),
            delta_AUROC_mean=("delta_AUROC", "mean"),
            sensitivity_mean=("sensitivity", "mean"),
            specificity_mean=("specificity", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(OUT / "missingness_probe_summary.csv", index=False)
    print(agg.to_string(index=False), flush=True)
    print(f"Wrote outputs under {OUT}", flush=True)


if __name__ == "__main__":
    main()
