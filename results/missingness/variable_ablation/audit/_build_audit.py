"""Export ablation scores by patient and date, plus fixed-cut confusion counts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/home/lpaz/lustre/lpaz/cancer-behavioral-trajectories")
OUT = ROOT / "results/missingness/variable_ablation"
AUDIT = OUT / "audit"
THR = 1.0596384140662845
N_BOOT = 2000
BOOT_SEED = 20261020


def confusion(y, alarm) -> dict:
    y = np.asarray(y, int)
    a = np.asarray(alarm, int)
    tp = int(((a == 1) & (y == 1)).sum())
    fn = int(((a == 0) & (y == 1)).sum())
    fp = int(((a == 1) & (y == 0)).sum())
    tn = int(((a == 0) & (y == 0)).sum())

    def r(num, den):
        return float(num / den) if den else float("nan")

    return {
        "n_decisions": int(len(y)),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "TP": tp,
        "FN": fn,
        "FP": fp,
        "TN": tn,
        "sensitivity": r(tp, tp + fn),
        "specificity": r(tn, tn + fp),
        "PPV": r(tp, tp + fp),
        "NPV": r(tn, tn + fn),
        "n_alarm": int(a.sum()),
    }


def main() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    obj = pd.read_csv(ROOT / "results/lda/val_2/anidada_estratificada/objetivo.csv")
    obj["id"] = obj["id"].astype(int)
    obj["study_day"] = obj["decision_study_day"].astype(int)
    obj["y"] = obj["outcome_120d"].astype(int)
    obj["event"] = obj["event"].astype(int)
    meta = obj[
        ["id", "study_day", "decision_date", "y", "event", "fecha_inicio", "fecha_fin"]
    ].copy()

    perf = pd.read_csv(OUT / "performance_by_scenario.csv")
    stored = pd.read_csv(ROOT / "results/alarm/base_analysis/decision_points_collapsed.csv")
    stored["id"] = stored["id"].astype(int)
    stored["study_day"] = stored["decision_day"].astype(int)
    frozen = meta.merge(stored[["id", "study_day", "AUC_W"]], on=["id", "study_day"], how="left")
    if len(frozen) != 1013 or frozen["AUC_W"].isna().any():
        raise SystemExit("frozen AUC_W does not cover the 1013 decisions")
    frozen["load"] = frozen["AUC_W"]
    frozen["alarm"] = (frozen["load"] >= THR).astype(int)

    # One full-model row: the stored alarm load (AUC_W), the series behind the
    # published 1013 / 114 / 155+ / 858− result. The unmasked re-encode is not
    # written out as a second reference.
    alarm_load = frozen.set_index(["id", "study_day"])["load"]
    alarm_on = frozen.set_index(["id", "study_day"])["alarm"]
    wide = meta.copy()
    long_parts = []
    conf_rows = []

    for rec in perf.itertuples(index=False):
        sc = pd.read_csv(OUT / "landmarks" / f"{rec.scenario}.csv")
        sc["id"] = sc["id"].astype(int)
        sc["study_day"] = sc["study_day"].astype(int)
        if len(sc) != 1013:
            raise SystemExit(f"{rec.scenario}: {len(sc)} rows")
        alarm_re = (sc["load"] >= THR).astype(int)
        n_mismatch = int((alarm_re.to_numpy() != sc["alarm"].astype(int).to_numpy()).sum())
        merged = meta.merge(
            sc[["id", "study_day", "load", "alarm", "valid", "pUF_m2", "pUF_m1", "pUF_m0"]],
            on=["id", "study_day"],
            how="left",
        )
        if merged["load"].isna().any():
            raise SystemExit(f"{rec.scenario}: missing loads after merge")
        merged["alarm"] = merged["alarm"].astype(int)
        if rec.scenario == "reference":
            key = list(zip(merged["id"], merged["study_day"]))
            merged["load"] = [float(alarm_load.loc[k]) for k in key]
            merged["alarm"] = [int(alarm_on.loc[k]) for k in key]
            merged["pUF_m2"] = np.nan
            merged["pUF_m1"] = np.nan
            merged["pUF_m0"] = np.nan
            n_mismatch = int((merged["alarm"].to_numpy() != (merged["load"].to_numpy() >= THR)).sum())
        merged["scenario"] = rec.scenario
        merged["family"] = rec.family
        merged["kept_variables"] = rec.kept_variables
        long_parts.append(
            merged[
                [
                    "id", "study_day", "decision_date", "y", "event", "scenario", "family",
                    "kept_variables", "load", "alarm", "valid", "pUF_m2", "pUF_m1", "pUF_m0",
                ]
            ]
        )
        wide[f"load_{rec.scenario}"] = merged["load"].to_numpy()
        wide[f"alarm_{rec.scenario}"] = merged["alarm"].to_numpy()
        wide[f"valid_{rec.scenario}"] = merged["valid"].to_numpy()
        row = confusion(merged.y, merged.alarm)
        row.update(
            scenario=rec.scenario,
            family=rec.family,
            kept_variables=rec.kept_variables,
            n_patients=int(merged.id.nunique()),
            threshold=THR,
            scored_on="all_1013_emitted",
            n_valid=int(merged["valid"].sum()),
            published_sensitivity=float(rec.sensitivity),
            published_specificity=float(rec.specificity),
            published_AUROC=float(rec.AUROC),
            sens_abs_diff=abs(row["sensitivity"] - float(rec.sensitivity)),
            spec_abs_diff=abs(row["specificity"] - float(rec.specificity)),
            alarm_vs_threshold_mismatches=n_mismatch,
        )
        conf_rows.append(row)

    ref = next(part for part in long_parts if (part["scenario"] == "reference").all())
    ref_cell = confusion(ref["y"], ref["alarm"])
    if (ref_cell["TP"], ref_cell["FN"], ref_cell["FP"], ref_cell["TN"]) != (137, 18, 471, 387):
        raise SystemExit(f"reference confusion is not the alarm report: {ref_cell}")
    if int((ref["y"] == 1).sum()) != 155 or int((ref["y"] == 0).sum()) != 858:
        raise SystemExit("reference is not 155 positive and 858 negative")
    if ref["id"].nunique() != 114 or len(ref) != 1013:
        raise SystemExit("reference is not 1013 decisions of 114 patients")

    long = pd.concat(long_parts, ignore_index=True)
    if (long["scenario"] == "frozen_AUC_W").any() or (long["family"] == "baseline").any():
        raise SystemExit("a second full-model row is still in the export")
    long.to_csv(AUDIT / "scores_by_patient_date.csv", index=False)
    wide.to_csv(AUDIT / "scores_wide_by_patient_date.csv", index=False)
    conf = pd.DataFrame(conf_rows)
    conf.to_csv(AUDIT / "confusion_fixed_threshold.csv", index=False)

    patients = (
        meta.groupby("id", as_index=False)
        .agg(
            n_decisions=("study_day", "size"),
            n_positive_decisions=("y", "sum"),
            first_decision=("decision_date", "min"),
            last_decision=("decision_date", "max"),
            event_ever=("event", "max"),
        )
    )
    patients.to_csv(AUDIT / "patients_evaluated.csv", index=False)

    sport = wide[
        [
            "id", "study_day", "decision_date", "y", "event",
            "load_reference", "alarm_reference",
            "load_drop_practiced_sport", "alarm_drop_practiced_sport",
            "valid_reference", "valid_drop_practiced_sport",
        ]
    ].copy()
    sport["delta_load_vs_reference"] = sport["load_drop_practiced_sport"] - sport["load_reference"]

    def cell(y, alarm):
        return np.where(y == 1, np.where(alarm == 1, "TP", "FN"), np.where(alarm == 1, "FP", "TN"))

    sport["cell_reference"] = cell(sport.y, sport.alarm_reference)
    sport["cell_drop_sport"] = cell(sport.y, sport.alarm_drop_practiced_sport)
    sport["transition_vs_reference"] = sport["cell_reference"] + "->" + sport["cell_drop_sport"]
    sport.to_csv(AUDIT / "sport_drop_by_decision.csv", index=False)
    trans = (
        sport.groupby(["y", "cell_reference", "cell_drop_sport", "transition_vs_reference"], as_index=False)
        .size()
        .rename(columns={"size": "n"})
    )
    trans.to_csv(AUDIT / "sport_drop_transitions.csv", index=False)

    phone = wide[
        [
            "id", "study_day", "decision_date", "y", "event",
            "load_only_app", "alarm_only_app", "valid_only_app",
            "load_only_group_phone", "alarm_only_group_phone", "valid_only_group_phone",
            "load_drop_app_usage_total", "alarm_drop_app_usage_total",
            "load_drop_group_phone", "alarm_drop_group_phone",
        ]
    ].copy()
    phone["abs_diff_only_app_vs_only_group_phone"] = (
        phone["load_only_app"] - phone["load_only_group_phone"]
    ).abs()
    phone["alarm_discordant_only"] = (
        phone["alarm_only_app"] != phone["alarm_only_group_phone"]
    ).astype(int)
    phone["abs_diff_drop_app_vs_drop_group_phone"] = (
        phone["load_drop_app_usage_total"] - phone["load_drop_group_phone"]
    ).abs()
    phone["alarm_discordant_drop"] = (
        phone["alarm_drop_app_usage_total"] != phone["alarm_drop_group_phone"]
    ).astype(int)
    phone.to_csv(AUDIT / "phone_vs_app_by_decision.csv", index=False)

    definition = {
        "population": {
            "source": "results/lda/val_2/anidada_estratificada/objetivo.csv",
            "n_decisions": 1013,
            "n_patients": int(meta.id.nunique()),
            "n_positive_outcome_120d": int(meta.y.sum()),
            "n_negative": int((meta.y == 0).sum()),
            "n_patients_with_at_least_one_positive_decision": int(
                (patients.n_positive_decisions > 0).sum()
            ),
            "outcome": "outcome_120d at each decision (y). event is the patient-level event flag carried on the decision row.",
            "encode_cohort": "all 175 DB1 daily patients; scores reported only on the 1013 decisions of 114 patients",
            "reference_load": (
                "results/alarm/base_analysis/decision_points_collapsed.csv column AUC_W, "
                "the 1013-decision alarm (114 patients, 155 positive, 858 negative). "
                "There is no second full-model row."
            ),
        },
        "fixed_threshold": {
            "name": "THR_SUM",
            "value": THR,
            "rule": "alarm = 1 if load >= threshold. The cut is not re-chosen inside a scenario or inside the bootstrap.",
            "score": "load = sum of LDA probabilities of unfavourable topics 3, 4 and 5 over the three 30-day blocks",
            "scored_on": "all 1013 emitted loads. a0 imputes a blanked input, so every scenario emits 1013 scores. valid is a coverage flag and is not the denominator of sensitivity or specificity.",
        },
        "bootstrap": {
            "name": "patient-weighted bootstrap, percentile interval",
            "n_boot": N_BOOT,
            "seed": BOOT_SEED,
            "generator": "numpy.random.default_rng(20261020)",
            "unit": "patient. There are 114 patients. Each replicate draws 114 patient ids with replacement.",
            "weight": "each decision is weighted by how many times its patient was drawn. All decisions of a drawn patient are kept.",
            "point_estimate": "unweighted classification on the 1013 decisions. The interval is the 2.5 and 97.5 percentiles of the 2000 weighted replicates. Replicates with a non-finite metric are dropped; the interval is reported when at least 20 finite replicates remain.",
            "metrics_inside": ["AUROC with sample_weight", "sensitivity", "specificity", "PPV", "NPV"],
            "threshold_inside_replicate": "fixed at 1.0596384140662845",
            "same_as": "results/alarm/runs/Evento_DB1_clock/Bt_vs_mensual/youden_1016_teb2.csv (same method and seed)",
            "paired_auroc": "AUROC(scenario) - AUROC(unmasked re-encode), same draws and seed. The reference row of performance_by_scenario.csv is the frozen stored AUC_W, not that re-encode.",
            "code": "scripts/03_analysis/alarm/run_variable_ablation.py patient_bootstrap_ci",
        },
        "checks": {
            "max_abs_diff_sensitivity_vs_published": float(conf["sens_abs_diff"].max()),
            "max_abs_diff_specificity_vs_published": float(conf["spec_abs_diff"].max()),
            "reference_confusion_TP_FN_FP_TN": [
                int(x) for x in conf.loc[conf.scenario == "reference", ["TP", "FN", "FP", "TN"]].iloc[0]
            ],
            "alarm_column_vs_threshold_mismatches": int(conf.alarm_vs_threshold_mismatches.sum()),
            "only_app_vs_only_group_phone": {
                "same_kept_variable": "app_usage_total",
                "max_abs_load_diff": float(phone.abs_diff_only_app_vs_only_group_phone.max()),
                "mean_abs_load_diff": float(phone.abs_diff_only_app_vs_only_group_phone.mean()),
                "n_alarm_discordant": int(phone.alarm_discordant_only.sum()),
                "n_valid_discordant": int(
                    (phone.valid_only_app != phone.valid_only_group_phone).sum()
                ),
                "pearson": float(np.corrcoef(phone.load_only_app, phone.load_only_group_phone)[0, 1]),
            },
            "drop_app_vs_drop_group_phone": {
                "same_kept_variables": "all ablation columns except app_usage_total",
                "max_abs_load_diff": float(phone.abs_diff_drop_app_vs_drop_group_phone.max()),
                "mean_abs_load_diff": float(phone.abs_diff_drop_app_vs_drop_group_phone.mean()),
                "n_alarm_discordant": int(phone.alarm_discordant_drop.sum()),
            },
        },
    }
    (AUDIT / "BOOTSTRAP.json").write_text(json.dumps(definition, indent=2), encoding="utf-8")
    print(json.dumps(definition["checks"], indent=2))
    print(trans.to_string(index=False))
    print(
        conf.loc[
            conf.scenario.isin(
                [
                    "reference",
                    "drop_practiced_sport",
                    "only_app",
                    "only_group_phone",
                ]
            ),
            ["scenario", "TP", "FN", "FP", "TN", "sensitivity", "specificity"],
        ].to_string(index=False)
    )
    print("wrote", AUDIT, "long", len(long), "wide", wide.shape)


if __name__ == "__main__":
    main()
