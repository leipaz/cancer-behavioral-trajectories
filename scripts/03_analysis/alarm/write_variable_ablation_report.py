#!/usr/bin/env python3
"""Rebuild variable_ablation report.md / report.docx from the CSVs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/missingness/variable_ablation"


def bracket(point: float, lo: float, hi: float, digits: int = 3) -> str:
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def delta(point: float, lo: float | None = None, hi: float | None = None) -> str:
    body = f"{point:+.3f}"
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return body
    return f"{body} [{lo:+.3f}, {hi:+.3f}]"


def main() -> None:
    perf = pd.read_csv(OUT / "performance_by_scenario.csv").set_index("scenario")
    step = pd.read_csv(OUT / "stepwise" / "stepwise_path_compact.csv")

    def row(name: str) -> pd.Series:
        return perf.loc[name]

    lines = [
        "# Input-variable ablation (frozen VQ-VAE / DCABP)",
        "",
        "Addresses whether DCABPs add value beyond single variables or variable subsets, without retraining. An input variable or behaviour block is blanked or kept everywhere; a0 imputes blanks, then day codes, topics and the alarm load are recomputed.",
        "",
        "Because of how the VQ-VAE a0 is set up, every day still receives a code and every decision still gets a load: blanked inputs are imputed, so there is full coverage of all days. This ablation is therefore read from the performance side only — how AUROC and the fixed cut change when variables are removed or kept — not from coverage.",
        "",
        "## Design",
        "",
        "- Encoding cohort: 175 DB1 patients.",
        "- Evaluation set: the 1013 decisions (114 patients; 155+/858−). Same landmarks as the alarm Youden cut.",
        "- Frozen models: VQ-VAE a0, LDA vdec25, unfavourable topics 3+4+5, load threshold 1.0596384140662845.",
        "- Discrimination: AUROC and cut-point metrics on all 1013 emitted loads (a0 always scores).",
        "- Uncertainty: same patient-weighted bootstrap for every scenario — 2000 resamples, seed 20261020. Paired AUROC difference versus unmasked re-encode.",
        "- LDA topic inference: deterministic (seed 20261103 mixed with each 30-day code window). Same codes always give the same topic mix.",
        "- Absolute reference in the tables: frozen alarm load, AUROC 0.702. The unmasked re-encode of all nine variables on the same 1013 decisions (same deterministic LDA) gives AUROC 0.703 and is the control for Δ AUROC; sensitivity is unchanged, specificity moves from 0.451 to 0.452 because one decision (81009@120) crosses the cut.",
        "",
        "Ablatable inputs (9):",
        "",
        "| Block | Variables |",
        "|---|---|",
        "| activity | steps, walking, practiced sport |",
        "| mobility | distance, time at home, clusters |",
        "| phone | app usage |",
        "| sleep | sleep start and duration |",
        "",
        "## 1. Drop one variable (leave-one-out)",
        "",
        "The AUROC change is the contribution of that signal inside the joint model.",
        "",
        "| Variable dropped | AUROC (n=1013) | Δ AUROC vs ref |",
        "|---|---|---|",
        f"| (none, frozen) | {bracket(row('reference').AUROC, row('reference').AUROC_lo, row('reference').AUROC_hi)} | — |",
    ]

    drop_order = [
        "drop_practiced_sport",
        "drop_sleep_start",
        "drop_steps_steps_total",
        "drop_activity_walking",
        "drop_location_time_home",
        "drop_sleep_duration",
        "drop_location_distance",
        "drop_location_clusters_count",
        "drop_app_usage_total",
    ]
    labels = {
        "drop_practiced_sport": "practiced_sport",
        "drop_sleep_start": "sleep_start",
        "drop_steps_steps_total": "steps_steps_total",
        "drop_activity_walking": "activity_walking",
        "drop_location_time_home": "location_time_home",
        "drop_sleep_duration": "sleep_duration",
        "drop_location_distance": "location_distance",
        "drop_location_clusters_count": "location_clusters_count",
        "drop_app_usage_total": "app_usage_total",
    }
    for name in sorted(drop_order, key=lambda n: row(n).AUROC):
        r = row(name)
        lines.append(
            f"| {labels[name]} | {bracket(r.AUROC, r.AUROC_lo, r.AUROC_hi)} | "
            f"{delta(r.AUROC_diff_vs_ref, r.AUROC_diff_lo, r.AUROC_diff_hi)} |"
        )

    lines += [
        "",
        "Reading: no single drop collapses discrimination except practiced_sport; removing it drives specificity to ~0.08 (the alarm fires almost always). Dropping steps or walking changes AUROC little and the difference CIs cross 0. Dropping app usage does not hurt AUROC.",
        "",
        "## 2. Drop one block (leave-one-group)",
        "",
        "| Block dropped | AUROC | Δ AUROC vs ref |",
        "|---|---|---|",
    ]
    for name, lab in [
        ("drop_group_activity", "activity"),
        ("drop_group_sleep", "sleep"),
        ("drop_group_mobility", "mobility"),
        ("drop_group_phone", "phone"),
    ]:
        r = row(name)
        lines.append(
            f"| {lab} | {bracket(r.AUROC, r.AUROC_lo, r.AUROC_hi)} | "
            f"{delta(r.AUROC_diff_vs_ref, r.AUROC_diff_lo, r.AUROC_diff_hi)} |"
        )

    lines += [
        "",
        "Activity is the only block whose removal clearly lowers AUROC (difference CI excludes 0). Mobility and phone look redundant in that marginal sense inside the full model. Sleep costs ~0.05, with a CI that still crosses 0.",
        "",
        "## 3. Keep only one block",
        "",
        "| Only | AUROC (n=1013) | Δ AUROC |",
        "|---|---|---|",
    ]
    for name, lab in [
        ("only_group_activity", "activity"),
        ("only_group_sleep", "sleep"),
        ("only_group_mobility", "mobility"),
        ("only_group_phone", "phone"),
    ]:
        r = row(name)
        lines.append(
            f"| {lab} | {bracket(r.AUROC, r.AUROC_lo, r.AUROC_hi)} | "
            f"{delta(r.AUROC_diff_vs_ref, r.AUROC_diff_lo, r.AUROC_diff_hi)} |"
        )

    lines += [
        "",
        "No single block reaches the reference. Activity is the best subset among the four. Phone only is the same keep-set as app only below (`app_usage_total`); with deterministic LDA inference the two rows match.",
        "",
        "## 4. Build from scratch (add-in)",
        "",
        "### One variable",
        "",
        "| Only | AUROC (n=1013) | Δ AUROC |",
        "|---|---|---|",
    ]
    for name, lab in [
        ("only_practiced_sport", "practiced_sport"),
        ("only_steps", "steps"),
        ("only_walking", "walking"),
        ("only_distance", "distance"),
        ("only_time_home", "time_home"),
        ("only_app", "app"),
        ("only_sleep_duration", "sleep_duration"),
    ]:
        r = row(name)
        lines.append(
            f"| {lab} | {bracket(r.AUROC, r.AUROC_lo, r.AUROC_hi)} | {delta(r.AUROC_diff_vs_ref)} |"
        )

    lines += [
        "",
        "### Two variables",
        "",
        "| Pair | AUROC (n=1013) | Δ AUROC |",
        "|---|---|---|",
    ]
    for name, lab in [
        ("sport_steps", "sport + steps"),
        ("sport_distance", "sport + distance"),
        ("sport_sleep", "sport + sleep"),
        ("steps_distance", "steps + distance"),
        ("steps_sleep", "steps + sleep"),
        ("steps_app", "steps + app"),
        ("distance_app", "distance + app"),
    ]:
        r = row(name)
        lines.append(
            f"| {lab} | {bracket(r.AUROC, r.AUROC_lo, r.AUROC_hi)} | {delta(r.AUROC_diff_vs_ref)} |"
        )

    lines += [
        "",
        "### Three variables",
        "",
        "| Triplet | AUROC (n=1013) | Δ AUROC |",
        "|---|---|---|",
    ]
    for name, lab in [
        ("sport_steps_distance", "sport + steps + distance"),
        ("sport_steps_sleep", "sport + steps + sleep"),
        ("steps_distance_app", "steps + distance + app"),
        ("steps_sleep_app", "steps + sleep + app"),
        ("steps_home_app", "steps + time_home + app"),
    ]:
        r = row(name)
        lines.append(
            f"| {lab} | {bracket(r.AUROC, r.AUROC_lo, r.AUROC_hi)} | {delta(r.AUROC_diff_vs_ref)} |"
        )

    best_one = max(
        [("only_practiced_sport", "practiced_sport"), ("only_steps", "steps")],
        key=lambda x: row(x[0]).AUROC,
    )
    best_three = max(
        ["sport_steps_distance", "sport_steps_sleep", "steps_distance_app"],
        key=lambda n: row(n).AUROC,
    )
    lines += [
        "",
        f"With one or a few variables, AUROC stays well below 0.70. `{labels.get(best_one[0], best_one[1])}` alone is among the strongest single inputs "
        f"({row(best_one[0]).AUROC:.3f}); among short combinations the best here is "
        f"{best_three.replace('_', '+')} ({row(best_three).AUROC:.3f}), still below reference.",
        "",
        "## 5. Greedy stepwise cascades",
        "",
        "Same frozen pipeline and the same bootstrap (2000, seed 20261020). At each step the algorithm tries every single add or drop and keeps the move with the highest AUROC on the 1013 imputed loads.",
        "",
        "### Forward (empty → all nine)",
        "",
        "| Step | Move | n | AUROC (n=1013) | Δ vs ref |",
        "|---|---|---:|---|---|",
    ]
    fwd = step[step.family == "forward"]
    for rec in fwd.itertuples(index=False):
        move = rec.move.replace("start_empty", "start empty").replace("add_", "+ ")
        lines.append(
            f"| {rec.step} | {move} | {rec.n_kept} | "
            f"{bracket(rec.AUROC, rec.AUROC_lo, rec.AUROC_hi)} | {delta(rec.AUROC_diff_vs_ref)} |"
        )

    peak = fwd.loc[fwd.AUROC.idxmax()]
    lines += [
        "",
        f"Peak at {int(peak.n_kept)} variables ({peak.kept_variables.replace('|', ', ')}): "
        f"AUROC {peak.AUROC:.3f}, compared with the full nine-variable frozen reference "
        f"({row('reference').AUROC:.3f}).",
        "",
        "### Backward (all nine → one)",
        "",
        "| Step | Move | n | AUROC (n=1013) |",
        "|---|---|---:|---|",
    ]
    back = step[step.family == "backward"]
    for rec in back.itertuples(index=False):
        move = rec.move.replace("start_all", "start all").replace("drop_", "− ")
        lines.append(f"| {rec.step} | {move} | {rec.n_kept} | {rec.AUROC:.3f} |")

    lines += [
        "",
        "### Bidirectional stepwise (add or drop until no AUROC gain)",
        "",
    ]
    bi = step[step.family == "stepwise"]
    path = " → ".join(
        rec.move.replace("add_", "").replace("drop_", "−")
        for rec in bi.itertuples(index=False)
        if rec.step > 0
    )
    last = bi.iloc[-1]
    lines += [
        f"Stops at the same core as the forward peak when that is the greedy optimum:",
        "",
        f"`{path}` → stop (AUROC {last.AUROC:.3f}).",
        "",
        "## Take-home for reviewers",
        "",
        f"1. A single variable does not replace DCABPs. The strongest alone is practiced_sport (AUROC {row('only_practiced_sport').AUROC:.3f}); steps alone ~{row('only_steps').AUROC:.2f}; reference {row('reference').AUROC:.2f}.",
        f"2. Inside the full model, the activity block is the critical one. Dropping it costs ~{abs(row('drop_group_activity').AUROC_diff_vs_ref):.2f} AUROC. Variable-wise, practiced_sport hurts most. Mobility and phone add little marginally (overlap / redundancy).",
        "3. Going from 1→2→3 variables does not recover discrimination. That supports the claim that DCABP value sits in the joint representation (day profiles → topics), not in one wearable channel.",
        f"4. Greedy stepwise converges on a compact core with AUROC {peak.AUROC:.3f}, close to or above the full nine-variable set under this frozen encoding.",
        "5. Parsimony is secondary here: several phone-derived signals do not raise acquisition cost like a biomarker panel; the useful criterion is prediction, not fewer variables.",
        "",
        "## Limitation",
        "",
        "This is ablation with frozen parameters (codebook and LDA were learned with all nine variables). It is not the same as retraining VQ-VAE/LDA on the subset alone; that would be a second experiment if one wants to separate learned representation from inference-time masking. The stepwise paths are greedy and can miss better non-nested subsets.",
        "",
    ]

    text = "\n".join(lines)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print("wrote", OUT / "report.md")

    try:
        from docx import Document
    except ImportError:
        print("python-docx not available; skipped report.docx")
        return

    doc = Document()
    for block in text.split("\n\n"):
        block = block.strip("\n")
        if not block:
            continue
        if block.startswith("# "):
            doc.add_heading(block[2:], level=1)
        elif block.startswith("## "):
            doc.add_heading(block[3:], level=2)
        elif block.startswith("### "):
            doc.add_heading(block[4:], level=3)
        elif block.startswith("|"):
            rows = [ln for ln in block.splitlines() if ln.startswith("|")]
            rows = [ln for ln in rows if not set(ln.replace("|", "").strip()) <= {"-", " "}]
            if not rows:
                continue
            cells = [[c.strip() for c in ln.strip("|").split("|")] for ln in rows]
            table = doc.add_table(rows=len(cells), cols=len(cells[0]))
            for i, crow in enumerate(cells):
                for j, val in enumerate(crow):
                    table.rows[i].cells[j].text = val
        else:
            for ln in block.splitlines():
                if ln.startswith("- "):
                    doc.add_paragraph(ln[2:], style="List Bullet")
                elif ln[:2].isdigit() and ln[1:3] == ". ":
                    doc.add_paragraph(ln[3:], style="List Number")
                else:
                    doc.add_paragraph(ln)
    doc.save(OUT / "report.docx")
    print("wrote", OUT / "report.docx")


if __name__ == "__main__":
    main()
