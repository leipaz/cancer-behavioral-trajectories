#!/usr/bin/env python3
"""Greedy stepwise add/drop of VQ-VAE input variables (frozen a0 + LDA).

Same structure as run_variable_ablation.py: 1013 objetivo decisions, a0 always
emits a load, no missingness seeds, no retrain. Selection criterion is AUROC
on the 1013 imputed loads. Observed support is recorded but never used to
choose the next step.

Three cascades:
  forward   — start empty, greedily add the variable that maximises AUROC
  backward  — start with all nine, greedily drop the variable that maximises AUROC
  stepwise  — bidirectional: at each step try every add and every drop, take
              the single move with the highest AUROC; stop when no move improves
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
import run_variable_ablation as abl  # noqa: E402
from sport_missing import ALARM_SPORT_RULE as SPORT_RULE, load_daily_for_alarm  # noqa: E402
from vqvae import constants as c  # noqa: E402
from vqvae.data import load_scaler_params  # noqa: E402
from vqvae.inference import load_models  # noqa: E402

ROOT = ramp.ROOT
OUT = ROOT / "results/missingness/variable_ablation/stepwise"
ABLATION_LANDMARKS = ROOT / "results/missingness/variable_ablation/landmarks"
COLS = list(abl.ABLATION_COLS)
THR_SUM = abl.THR_SUM
N_BOOT = abl.N_BOOT
BOOT_SEED = abl.BOOT_SEED


def keep_key(keep: tuple[str, ...] | set[str] | list[str]) -> str:
    return "|".join(sorted(keep))


def scenario_name(keep: tuple[str, ...]) -> str:
    if not keep:
        return "keep_none"
    if len(keep) == len(COLS) and set(keep) == set(COLS):
        return "reference"
    return "keep_" + "_".join(sorted(keep))


def auroc_of(scored: pd.DataFrame) -> float:
    return float(roc_auc_score(scored["y"], scored["load"]))


def observed_support(scored: pd.DataFrame) -> tuple[int, float]:
    n = int(scored["valid"].sum())
    return n, n / len(scored)


class Evaluator:
    """Encode + score a keep-set; reuse ablation landmark CSVs when present."""

    def __init__(self, daily, points, model, scaler, lda, dictionary, reference: pd.DataFrame):
        self.daily = daily
        self.points = points
        self.model = model
        self.scaler = scaler
        self.lda = lda
        self.dictionary = dictionary
        self.reference = reference
        self.cache: dict[str, pd.DataFrame] = {}
        self.alias = self._build_alias_map()

    @staticmethod
    def _build_alias_map() -> dict[str, str]:
        """Map keep-key → existing landmark stem from the fixed ablation grid."""
        aliases = {keep_key(COLS): "reference"}
        for col in COLS:
            aliases[keep_key(c for c in COLS if c != col)] = f"drop_{col}"
        for group, members in abl.DIMENSION_GROUPS.items():
            aliases[keep_key(members)] = f"only_group_{group}"
            aliases[keep_key(c for c in COLS if c not in members)] = f"drop_group_{group}"
        for name, keep in abl.ADDIN_KEEP.items():
            aliases[keep_key(keep)] = name
        return aliases

    def score_keep(self, keep: tuple[str, ...]) -> pd.DataFrame:
        key = keep_key(keep)
        if key in self.cache:
            return self.cache[key]

        stem = self.alias.get(key, scenario_name(keep))
        local = OUT / "landmarks" / f"{stem}.csv"
        shared = ABLATION_LANDMARKS / f"{stem}.csv"
        for path in (local, shared):
            if path.is_file():
                scored = pd.read_csv(path)
                if len(scored) == 1013 and int(scored.emitted.sum()) == 1013:
                    self.cache[key] = scored
                    print(f"  reuse {path.name}", flush=True)
                    return scored

        started = time.time()
        masked = abl.mask_keep_only(self.daily, keep)
        encoded = ramp.encode(masked, self.model, self.scaler)
        observed = ramp.observed_dates(masked)
        scored = ramp.score_landmarks(encoded, observed, self.points, self.lda, self.dictionary)
        if len(scored) != 1013 or int(scored.emitted.sum()) != 1013 or scored["load"].isna().any():
            raise SystemExit(f"{stem}: bad emission")
        local.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(local, index=False)
        self.cache[key] = scored
        print(f"  encode {stem} keep={len(keep)} {time.time() - started:.1f}s "
              f"AUROC={auroc_of(scored):.3f}", flush=True)
        return scored

    def metrics(self, keep: tuple[str, ...], move: str, step: int, family: str) -> dict:
        scored = self.score_keep(keep)
        n_valid, cov = observed_support(scored)
        row = {
            "family": family,
            "step": step,
            "move": move,
            "n_kept": len(keep),
            "kept_variables": keep_key(keep),
            "AUROC": auroc_of(scored),
            "n_valid": n_valid,
            "observed_support": cov,
            "n_emitted": 1013,
        }
        # bootstrap + paired diff vs full reference (same as ablation)
        summary = abl.summarize_scenario(
            scenario_name(keep), family, keep if keep else tuple(), scored, self.reference
        )
        for k in (
            "AUROC_lo", "AUROC_hi", "AUROC_diff_vs_ref", "AUROC_diff_lo", "AUROC_diff_hi",
            "sensitivity", "specificity", "PPV", "NPV",
        ):
            row[k] = summary[k]
        return row


def run_forward(ev: Evaluator) -> list[dict]:
    kept: list[str] = []
    remaining = list(COLS)
    rows = [ev.metrics(tuple(), "start_empty", 0, "forward")]
    step = 0
    while remaining:
        step += 1
        best_col, best_auc, best_keep = None, -np.inf, None
        print(f"forward step {step}: try {len(remaining)} adds", flush=True)
        for col in remaining:
            cand = tuple(sorted(kept + [col]))
            auc = auroc_of(ev.score_keep(cand))
            if auc > best_auc + 1e-12 or (abs(auc - best_auc) <= 1e-12 and (best_col is None or col < best_col)):
                best_col, best_auc, best_keep = col, auc, cand
        assert best_col is not None and best_keep is not None
        kept = list(best_keep)
        remaining = [c for c in remaining if c != best_col]
        rows.append(ev.metrics(best_keep, f"add_{best_col}", step, "forward"))
        print(f"  chose add {best_col} AUROC={best_auc:.3f} keep={kept}", flush=True)
    return rows


def run_backward(ev: Evaluator) -> list[dict]:
    kept = list(COLS)
    rows = [ev.metrics(tuple(sorted(kept)), "start_all", 0, "backward")]
    step = 0
    while len(kept) > 1:
        step += 1
        best_col, best_auc, best_keep = None, -np.inf, None
        print(f"backward step {step}: try {len(kept)} drops", flush=True)
        for col in kept:
            cand = tuple(sorted(c for c in kept if c != col))
            auc = auroc_of(ev.score_keep(cand))
            if auc > best_auc + 1e-12 or (abs(auc - best_auc) <= 1e-12 and (best_col is None or col < best_col)):
                best_col, best_auc, best_keep = col, auc, cand
        assert best_col is not None and best_keep is not None
        kept = list(best_keep)
        rows.append(ev.metrics(best_keep, f"drop_{best_col}", step, "backward"))
        print(f"  chose drop {best_col} AUROC={best_auc:.3f} keep={kept}", flush=True)
    return rows


def run_bidirectional(ev: Evaluator) -> list[dict]:
    """Greedy add-or-drop until no single move raises AUROC."""
    kept: set[str] = set()
    rows = [ev.metrics(tuple(), "start_empty", 0, "stepwise")]
    current_auc = rows[0]["AUROC"]
    step = 0
    while True:
        step += 1
        candidates: list[tuple[str, tuple[str, ...], float]] = []
        for col in COLS:
            if col not in kept:
                cand = tuple(sorted(kept | {col}))
                candidates.append((f"add_{col}", cand, auroc_of(ev.score_keep(cand))))
            else:
                cand = tuple(sorted(kept - {col}))
                candidates.append((f"drop_{col}", cand, auroc_of(ev.score_keep(cand))))
        print(f"stepwise step {step}: {len(candidates)} moves, current={current_auc:.3f}", flush=True)
        for move, cand, auc in sorted(candidates, key=lambda x: (-x[2], x[0])):
            print(f"    {move:40s} AUROC={auc:.3f}", flush=True)
        # Best move that strictly improves AUROC
        improved = [(m, k, a) for m, k, a in candidates if a > current_auc + 1e-12]
        if not improved:
            print("  stop: no improving add/drop", flush=True)
            break
        move, best_keep, best_auc = min(improved, key=lambda x: (-x[2], x[0]))
        kept = set(best_keep)
        current_auc = best_auc
        rows.append(ev.metrics(best_keep, move, step, "stepwise"))
        print(f"  chose {move} AUROC={best_auc:.3f} keep={sorted(kept)}", flush=True)
        if not kept:
            # empty set is allowed; next round can only add
            continue
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "landmarks").mkdir(parents=True, exist_ok=True)
    points = abl.landmarks_of()
    daily = load_daily_for_alarm(ramp.DAILY)
    if int(daily["user"].nunique()) != 175:
        raise SystemExit("expected 175 DB1 patients")

    model = load_models(c.DEFAULT_MODELS_DIR, modes=("a0",), device="cpu")["a0"]
    scaler = load_scaler_params(c.DEFAULT_SCALER)
    lda = LdaModel.load(str(ramp.LDA_PATH))
    dictionary = ramp.Dictionary_load()

    # Reference = all variables (reuse ablation landmarks)
    ref_path = ABLATION_LANDMARKS / "reference.csv"
    if not ref_path.is_file():
        raise SystemExit(f"missing {ref_path}")
    reference = pd.read_csv(ref_path)

    design = {
        "method": "greedy stepwise variable selection on frozen VQ-VAE a0 + LDA",
        "score": "AUROC on all 1013 emitted loads (imputed)",
        "observed_support": "recorded only; not used for selection",
        "cascades": ["forward", "backward", "stepwise (bidirectional until no AUROC gain)"],
        "sport_rule": SPORT_RULE,
        "variables": COLS,
        "threshold_sum": THR_SUM,
        "n_boot": N_BOOT,
        "boot_seed": BOOT_SEED,
        "lda_infer_seed": ramp.LDA_INFER_SEED,
        "ties": "higher AUROC wins; exact ties broken by lexicographic variable name",
    }
    (OUT / "PROVENANCE.json").write_text(json.dumps(design, indent=2), encoding="utf-8")
    print(json.dumps(design, indent=2), flush=True)

    ev = Evaluator(daily, points, model, scaler, lda, dictionary, reference)

    all_rows: list[dict] = []
    print("=== FORWARD ===", flush=True)
    all_rows.extend(run_forward(ev))
    print("=== BACKWARD ===", flush=True)
    all_rows.extend(run_backward(ev))
    print("=== STEPWISE (bidirectional) ===", flush=True)
    all_rows.extend(run_bidirectional(ev))

    frame = pd.DataFrame(all_rows)
    frame.to_csv(OUT / "stepwise_path.csv", index=False)

    # Compact path view
    compact = frame[["family", "step", "move", "n_kept", "kept_variables", "AUROC",
                     "AUROC_lo", "AUROC_hi", "AUROC_diff_vs_ref", "observed_support", "n_valid"]]
    compact.to_csv(OUT / "stepwise_path_compact.csv", index=False)
    print(compact.to_string(index=False), flush=True)
    print("done", OUT, flush=True)


if __name__ == "__main__":
    main()
