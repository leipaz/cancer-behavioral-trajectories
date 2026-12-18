#!/usr/bin/env python3
"""Variable ablation on the frozen VQ-VAE a0 + LDA alarm (no retrain).

Two deterministic families (no missingness seeds):

1) leave-one-out: blank one input variable everywhere, keep the rest
2) add-in: keep only one / two / three variables (dimension-aware shortlist)

Every scenario scores the same 1013 objetivo decisions. a0 imputes blanks as
zero in scaled space, so a load is always emitted. Coverage is a separate count:
a day is observed only if some kept variable is present; a decision is
evaluable if each of the three 30-day blocks still has >= 15 observed days.

Uncertainty is patient-clustered bootstrap (percentile), with paired AUROC
difference versus the all-variable reference. No deletion seeds.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from gensim.models import LdaModel
from sklearn.metrics import roc_auc_score

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parents[2]))
sys.path.insert(0, str(_SCRIPT_DIR))

import run_missingness_ramp as ramp  # noqa: E402
from sport_missing import ALARM_SPORT_RULE as SPORT_RULE, load_daily_for_alarm  # noqa: E402
from vqvae import constants as c  # noqa: E402
from vqvae.data import load_scaler_params  # noqa: E402
from vqvae.inference import load_models  # noqa: E402

ROOT = ramp.ROOT
OUT = ROOT / "results/missingness/variable_ablation"
OBJETIVO = ROOT / "results/lda/val_2/anidada_estratificada/objetivo.csv"
REF_LANDMARKS = (
    ROOT / "results/missingness/ramp_db1_175_sport_anyactivity/landmarks/reference.csv"
)

# Measured inputs that can be ablated. weekend is derived from the date.
ABLATION_COLS = [
    "sleep_start",
    "location_distance",
    "location_time_home",
    "sleep_duration",
    "activity_walking",
    "app_usage_total",
    "location_clusters_count",
    "steps_steps_total",
    "practiced_sport",
]

# Behavioural dimensions (leave-one-group-out / keep-only-group).
DIMENSION_GROUPS = {
    "activity": ["steps_steps_total", "activity_walking", "practiced_sport"],
    "mobility": ["location_distance", "location_time_home", "location_clusters_count"],
    "phone": ["app_usage_total"],
    "sleep": ["sleep_start", "sleep_duration"],
}

# Short add-in list: one variable per behavioural dimension (incl. practiced_sport),
# then pairs/triples. Sport-led sets reuse the early forward stepwise path.
ADDIN_KEEP = {
    "only_steps": ["steps_steps_total"],
    "only_walking": ["activity_walking"],
    "only_practiced_sport": ["practiced_sport"],
    "only_distance": ["location_distance"],
    "only_time_home": ["location_time_home"],
    "only_app": ["app_usage_total"],
    "only_sleep_duration": ["sleep_duration"],
    "steps_distance": ["steps_steps_total", "location_distance"],
    "steps_app": ["steps_steps_total", "app_usage_total"],
    "steps_sleep": ["steps_steps_total", "sleep_duration"],
    "sport_steps": ["practiced_sport", "steps_steps_total"],
    "sport_distance": ["practiced_sport", "location_distance"],
    "sport_sleep": ["practiced_sport", "sleep_duration"],
    "distance_app": ["location_distance", "app_usage_total"],
    "steps_distance_app": ["steps_steps_total", "location_distance", "app_usage_total"],
    "steps_home_app": ["steps_steps_total", "location_time_home", "app_usage_total"],
    "steps_sleep_app": ["steps_steps_total", "sleep_duration", "app_usage_total"],
    "sport_steps_distance": ["practiced_sport", "steps_steps_total", "location_distance"],
    "sport_steps_sleep": ["practiced_sport", "steps_steps_total", "sleep_duration"],
}

# Same patient-weighted bootstrap as the alarm Youden cut (teb2).
N_BOOT = 2000
BOOT_SEED = 20261020
THR_SUM = ramp.THR_SUM
FROZEN_YOUDEN = ROOT / "results/alarm/runs/Evento_DB1_clock/Bt_vs_mensual/youden_objetivo_teb2.csv"
STORED_LOADS = ROOT / "results/alarm/base_analysis/decision_points_collapsed.csv"


def landmarks_of() -> pd.DataFrame:
    frame = pd.read_csv(OBJETIVO)
    frame["id"] = frame["id"].astype(int)
    frame["study_day"] = frame["decision_study_day"].astype(int)
    frame["y"] = frame["outcome_120d"].astype(int)
    if len(frame) != 1013 or frame["id"].nunique() != 114:
        raise SystemExit(f"objetivo is {len(frame)} rows, {frame.id.nunique()} patients")
    return frame[["id", "study_day", "y"]]


def frozen_scored(points: pd.DataFrame) -> pd.DataFrame:
    """1013 decisions with the stored alarm load (AUC_W)."""
    stored = pd.read_csv(STORED_LOADS)
    stored["id"] = stored["id"].astype(int)
    stored["study_day"] = stored["decision_day"].astype(int)
    both = points.merge(stored[["id", "study_day", "AUC_W"]], on=["id", "study_day"], how="left")
    if len(both) != 1013 or both["AUC_W"].isna().any():
        raise SystemExit("frozen AUC_W missing for some of the 1013 decisions")
    out = both.rename(columns={"AUC_W": "load"}).copy()
    out["alarm"] = (out["load"] >= THR_SUM).astype(int)
    return out


def frozen_reference_metrics(points: pd.DataFrame) -> dict:
    """Absolute baseline = stored AUC_W, same bootstrap as every other scenario."""
    frozen = frozen_scored(points)
    perf = patient_bootstrap_ci(frozen, score_col="load")
    pred = frozen["load"].to_numpy() >= THR_SUM
    y = frozen["y"].to_numpy(dtype=int)
    tp = int(((pred) & (y == 1)).sum())
    fn = int(((~pred) & (y == 1)).sum())
    fp = int(((pred) & (y == 0)).sum())
    tn = int(((~pred) & (y == 0)).sum())
    if (tp, fn, fp, tn) != (137, 18, 471, 387):
        raise SystemExit(f"frozen confusion {tp}/{fn}/{fp}/{tn} != 137/18/471/387")
    # Sanity: CIs should match the published teb2 Youden table (same method/seed).
    if FROZEN_YOUDEN.is_file():
        youden = pd.read_csv(FROZEN_YOUDEN).iloc[0]
        for key in ("AUROC", "sensitivity", "specificity", "PPV", "NPV"):
            for side in ("lo", "hi"):
                got = perf[f"{key}_{side}"]
                exp = float(youden[f"{key}_{side}"])
                if abs(got - exp) > 1e-3:
                    print(f"warning: frozen {key}_{side}={got:.6f} vs teb2 {exp:.6f}", flush=True)
    return {
        "AUROC": perf["AUROC"],
        "AUROC_lo": perf["AUROC_lo"],
        "AUROC_hi": perf["AUROC_hi"],
        "sensitivity": perf["sensitivity"],
        "sensitivity_lo": perf["sensitivity_lo"],
        "sensitivity_hi": perf["sensitivity_hi"],
        "specificity": perf["specificity"],
        "specificity_lo": perf["specificity_lo"],
        "specificity_hi": perf["specificity_hi"],
        "PPV": perf["PPV"],
        "PPV_lo": perf["PPV_lo"],
        "PPV_hi": perf["PPV_hi"],
        "NPV": perf["NPV"],
        "NPV_lo": perf["NPV_lo"],
        "NPV_hi": perf["NPV_hi"],
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "baseline_source": "frozen_AUC_W_patient_bootstrap",
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
    }


def scenario_jobs() -> list[tuple[str, str, tuple[str, ...]]]:
    """(name, family, keep_cols)."""
    jobs = [("reference", "all", tuple(ABLATION_COLS))]
    for col in ABLATION_COLS:
        jobs.append((f"drop_{col}", "leave_one_out", tuple(c for c in ABLATION_COLS if c != col)))
    for group, members in DIMENSION_GROUPS.items():
        drop = set(members)
        jobs.append(
            (f"drop_group_{group}", "leave_one_group", tuple(c for c in ABLATION_COLS if c not in drop))
        )
        jobs.append((f"only_group_{group}", "keep_only_group", tuple(members)))
    for name, keep in ADDIN_KEEP.items():
        jobs.append((name, "add_in", tuple(keep)))
    return jobs


def mask_keep_only(frame: pd.DataFrame, keep: tuple[str, ...]) -> pd.DataFrame:
    """Blank every ablation column that is not in keep. weekend and ids stay."""
    out = frame.copy()
    drop = [col for col in ABLATION_COLS if col not in keep]
    if drop:
        out.loc[:, drop] = np.nan
    return out


def clasif(y, score, thr: float = THR_SUM, w=None) -> dict:
    """Point metrics; optional patient-frequency weights (teb2-style bootstrap)."""
    y = np.asarray(y, float)
    s = np.asarray(score, float)
    w = np.ones(len(y), float) if w is None else np.asarray(w, float)
    ok = np.isfinite(s) & np.isfinite(w) & (w >= 0)
    y, s, w = y[ok], s[ok], w[ok]
    out = {
        "n_scored": int(len(y)),
        "n_positive": int((y == 1).sum()) if len(y) else 0,
        "AUROC": np.nan,
        "sensitivity": np.nan,
        "specificity": np.nan,
        "PPV": np.nan,
        "NPV": np.nan,
    }
    if len(y) == 0 or float(w.sum()) <= 0:
        return out
    if len(np.unique(y)) > 1:
        out["AUROC"] = float(roc_auc_score(y, s, sample_weight=w))
    pred = s >= thr
    pos, neg = w * y, w * (1.0 - y)

    def r(a, b):
        return float(a / b) if b else np.nan

    tp, fn = float(pos[pred].sum()), float(pos[~pred].sum())
    fp, tn = float(neg[pred].sum()), float(neg[~pred].sum())
    out.update(
        {
            "sensitivity": r(tp, tp + fn),
            "specificity": r(tn, tn + fp),
            "PPV": r(tp, tp + fp),
            "NPV": r(tn, tn + fn),
        }
    )
    return out


def patient_bootstrap_ci(frame: pd.DataFrame, score_col: str = "load",
                         n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Patient-clustered bootstrap with frequency weights (same as teb2 Youden)."""
    base = clasif(frame["y"], frame[score_col])
    ids = np.array(sorted(frame["id"].unique()))
    pos = {pid: i for i, pid in enumerate(ids)}
    ix = frame["id"].map(pos).to_numpy()
    y = frame["y"].to_numpy(float)
    x = frame[score_col].to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    keys = ("AUROC", "sensitivity", "specificity", "PPV", "NPV")
    store = {k: [] for k in keys}
    for b in range(n_boot):
        counts = np.bincount(draws[b], minlength=len(ids)).astype(float)
        m = clasif(y, x, w=counts[ix])
        for k in keys:
            if np.isfinite(m[k]):
                store[k].append(m[k])
    out = dict(base)
    out["n_patients"] = int(len(ids))
    for k in keys:
        arr = np.asarray(store[k], float)
        if len(arr) >= 20:
            out[f"{k}_lo"] = float(np.quantile(arr, 0.025))
            out[f"{k}_hi"] = float(np.quantile(arr, 0.975))
        else:
            out[f"{k}_lo"] = out[f"{k}_hi"] = np.nan
    return out


def paired_auc_diff(frame: pd.DataFrame, score_col: str, ref_col: str = "load_ref",
                    n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Paired AUROC difference with the same patient-weighted bootstrap."""
    y = frame["y"].to_numpy(float)
    s = frame[score_col].to_numpy(float)
    r = frame[ref_col].to_numpy(float)
    point = float(roc_auc_score(y, s) - roc_auc_score(y, r))
    ids = np.array(sorted(frame["id"].unique()))
    pos = {pid: i for i, pid in enumerate(ids)}
    ix = frame["id"].map(pos).to_numpy()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    diffs = []
    for b in range(n_boot):
        counts = np.bincount(draws[b], minlength=len(ids)).astype(float)
        w = counts[ix]
        if np.unique(y[w > 0]).size < 2:
            continue
        diffs.append(
            float(roc_auc_score(y, s, sample_weight=w) - roc_auc_score(y, r, sample_weight=w))
        )
    return point, float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def summarize_scenario(name: str, family: str, keep: tuple[str, ...],
                       scored: pd.DataFrame, reference: pd.DataFrame) -> dict:
    both = scored.merge(
        reference[["id", "study_day", "y", "load", "valid", "alarm"]],
        on=["id", "study_day", "y"],
        suffixes=("", "_ref"),
    )
    if len(both) != 1013:
        raise SystemExit(f"{name}: merge with reference has {len(both)} rows")

    # Discrimination always on the full 1013 (imputed loads).
    perf = patient_bootstrap_ci(both, score_col="load")
    diff, diff_lo, diff_hi = paired_auc_diff(both, "load", "load_ref")

    n_valid = int(both["valid"].sum())
    n_valid_ref = int(both["valid_ref"].sum())
    lost = int(((both["valid_ref"] == 1) & (both["valid"] == 0)).sum())
    lost_pos = int(((both["valid_ref"] == 1) & (both["valid"] == 0) & (both["y"] == 1)).sum())
    still = both[(both["valid_ref"] == 1) & (both["valid"] == 1)]
    perf_common = patient_bootstrap_ci(still, score_col="load") if len(still) >= 2 else {}

    alarm_agree = float(np.mean(both["alarm"].to_numpy() == both["alarm_ref"].to_numpy()))
    load_mae = float(np.mean(np.abs(both["load"] - both["load_ref"])))
    load_r = float(np.corrcoef(both["load"], both["load_ref"])[0, 1])

    row = {
        "scenario": name,
        "family": family,
        "n_kept_variables": len(keep),
        "kept_variables": "|".join(keep),
        "n_landmarks": 1013,
        "n_emitted": int(both["emitted"].sum()),
        "n_valid": n_valid,
        "coverage": n_valid / 1013.0,
        "n_valid_ref": n_valid_ref,
        "coverage_ref": n_valid_ref / 1013.0,
        "n_points_lost_valid": lost,
        "n_lost_positive": lost_pos,
        "load_mae_vs_ref": load_mae,
        "load_pearson_vs_ref": load_r,
        "alarm_agreement": alarm_agree,
        "AUROC": perf["AUROC"],
        "AUROC_lo": perf["AUROC_lo"],
        "AUROC_hi": perf["AUROC_hi"],
        "sensitivity": perf["sensitivity"],
        "sensitivity_lo": perf["sensitivity_lo"],
        "sensitivity_hi": perf["sensitivity_hi"],
        "specificity": perf["specificity"],
        "specificity_lo": perf["specificity_lo"],
        "specificity_hi": perf["specificity_hi"],
        "PPV": perf["PPV"],
        "PPV_lo": perf["PPV_lo"],
        "PPV_hi": perf["PPV_hi"],
        "NPV": perf["NPV"],
        "NPV_lo": perf["NPV_lo"],
        "NPV_hi": perf["NPV_hi"],
        "AUROC_diff_vs_ref": diff,
        "AUROC_diff_lo": diff_lo,
        "AUROC_diff_hi": diff_hi,
        "common_n_scored": perf_common.get("n_scored", np.nan),
        "common_AUROC": perf_common.get("AUROC", np.nan),
        "common_AUROC_lo": perf_common.get("AUROC_lo", np.nan),
        "common_AUROC_hi": perf_common.get("AUROC_hi", np.nan),
        "threshold": THR_SUM,
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
    }
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "landmarks").mkdir(parents=True, exist_ok=True)
    points = landmarks_of()
    daily = load_daily_for_alarm(ramp.DAILY)
    n_patients = int(daily["user"].nunique())
    if n_patients != 175:
        raise SystemExit(f"expected 175 DB1 patients, found {n_patients}")
    missing = sorted(set(points.id) - set(daily["user"].astype(int)))
    if missing:
        raise SystemExit(f"landmark patients absent from daily: {missing}")

    design = {
        "daily": str(ramp.DAILY.relative_to(ROOT)),
        "population": "1013 objetivo landmarks, 114 patients; encode all 175 DB1",
        "sport_rule": SPORT_RULE,
        "models_fixed": {
            "vqvae": "models/vq-vae/vqvae_a0.pt",
            "lda": str(ramp.LDA_PATH.relative_to(ROOT)),
            "unfavourable_topics": list(ramp.UNFAV),
            "threshold_sum": THR_SUM,
        },
        "ablation_columns": ABLATION_COLS,
        "dimension_groups": {k: list(v) for k, v in DIMENSION_GROUPS.items()},
        "add_in_scenarios": {k: list(v) for k, v in ADDIN_KEEP.items()},
        "no_missingness_seeds": True,
        "uncertainty": (
            f"patient-weighted bootstrap percentile ({N_BOOT}, seed {BOOT_SEED}; "
            "same as teb2 Youden); paired AUROC vs unmasked re-encode"
        ),
        "discrimination_set": "all 1013 emitted loads (a0 imputes blanked variables)",
        "coverage": (
            f"valid if each of three 30-day blocks has >= {ramp.MIN_OBS} days with "
            "at least one kept measurement (weekend does not count alone)"
        ),
        "reference_source": (
            str(REF_LANDMARKS.relative_to(ROOT)) if REF_LANDMARKS.is_file() else "recomputed"
        ),
        "reference_baseline": (
            "frozen stored AUC_W with the same patient-weighted bootstrap as every scenario; "
            "scenario Δ AUROC vs unmasked re-encode"
        ),
        "lda_infer_seed": ramp.LDA_INFER_SEED,
        "lda_infer_note": (
            "get_document_topics is seeded from LDA_INFER_SEED and the 30-day code window "
            "so the same codes always yield the same topic mix"
        ),
    }
    (OUT / "PROVENANCE.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    print(json.dumps({k: design[k] for k in ("population", "no_missingness_seeds", "uncertainty")}, indent=2),
          flush=True)

    model = load_models(c.DEFAULT_MODELS_DIR, modes=("a0",), device="cpu")["a0"]
    scaler = load_scaler_params(c.DEFAULT_SCALER)
    lda = LdaModel.load(str(ramp.LDA_PATH))
    dictionary = ramp.Dictionary_load()

    def run_one(name: str, keep: tuple[str, ...]) -> pd.DataFrame:
        dest = OUT / "landmarks" / f"{name}.csv"
        if dest.exists():
            scored = pd.read_csv(dest)
            print("skip", name, flush=True)
            return scored
        started = time.time()
        masked = daily if name == "reference" else mask_keep_only(daily, keep)
        encoded = ramp.encode(masked, model, scaler)
        observed = ramp.observed_dates(masked)
        scored = ramp.score_landmarks(encoded, observed, points, lda, dictionary)
        if len(scored) != 1013 or int(scored.emitted.sum()) != 1013 or scored["load"].isna().any():
            raise SystemExit(f"{name}: {int(scored.emitted.sum())} loads of {len(scored)}")
        scored.to_csv(dest, index=False)
        print(f"{name} keep={len(keep)} {time.time() - started:.1f}s "
              f"valid={int(scored.valid.sum())}/1013", flush=True)
        return scored

    jobs = scenario_jobs()
    # Always re-encode reference with the current LDA inference seeding.
    # (Do not copy a cached ramp reference.csv: that would keep old topic draws.)

    reference = None
    rows = []
    for name, family, keep in jobs:
        scored = run_one(name, keep)
        if name == "reference":
            reference = scored
            # Sanity vs frozen collapsed load.
            stored = pd.read_csv(STORED_LOADS)
            stored["id"] = stored["id"].astype(int)
            stored["study_day"] = stored["decision_day"].astype(int)
            chk = reference.merge(stored[["id", "study_day", "AUC_W"]], on=["id", "study_day"], how="left")
            mae = float(np.mean(np.abs(chk["load"] - chk["AUC_W"])))
            flips = int(np.sum((chk["load"] >= THR_SUM) != (chk["AUC_W"] >= THR_SUM)))
            print(f"reference load MAE vs collapsed AUC_W = {mae:.4f} (alarm flips={flips})", flush=True)
            (OUT / "reference_vs_collapsed.json").write_text(
                json.dumps(
                    {
                        "mae_vs_collapsed_AUC_W": mae,
                        "n": 1013,
                        "n_alarm_flips_vs_frozen": flips,
                        "sport_rule": SPORT_RULE,
                        "note": (
                            "Report reference row uses frozen AUC_W + teb2 CIs; "
                            "scenario Δ AUROC stays vs this unmasked re-encode."
                        ),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        assert reference is not None
        row = summarize_scenario(name, family, keep, scored, reference)
        if name == "reference":
            # Overlay absolute frozen baseline so the report matches the alarm.
            row.update(frozen_reference_metrics(points))
        rows.append(row)
        print(
            f"  {name} AUROC={row['AUROC']:.3f} [{row['AUROC_lo']:.3f},{row['AUROC_hi']:.3f}] "
            f"diff={row['AUROC_diff_vs_ref']:+.3f} coverage={row['coverage']:.3f} "
            f"({row['n_valid']}/1013)",
            flush=True,
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "performance_by_scenario.csv", index=False)
    print("done", OUT, flush=True)


if __name__ == "__main__":
    main()
