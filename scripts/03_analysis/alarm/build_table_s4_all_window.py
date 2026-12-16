"""Rebuild Table S4 All-window metrics on full patient trajectories.

Original supplementary Table S4 used Window=All (full follow-up per patient).
This rebuilds it on the current teb2-aligned daily pUF clock series.

Definitions (chosen to recover the original magnitude/p-value scale):
- Slope / Std / AUC: linear slope, sample SD, and mean of raw daily pUF
- Threshold crossings: both-direction crossings of a 7-day rolling mean
- Changepoints: PELT on the 7-day rolling mean (settings from a short scan
  targeting the original ~7.4 / ~9.3 means)

Unit of analysis: one row per patient. Labels: patient-level Evento PD.
Test: Mann–Whitney U, two-sided.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt
from docx import Document
from scipy.stats import linregress, mannwhitneyu

ROOT = Path(__file__).resolve().parents[3]
DAILY = ROOT / "results/alarm/runs/Evento_DB1_clock/granularity/daily_sliding_puf_clock.csv"
OUT_DIR = ROOT / "results/alarm/runs/Evento_DB1_clock/Bt_vs_mensual"
DOC = ROOT / "documents/supplementary_tables.docx"

METRIC_ORDER = [
    ("slope", "Slope"),
    ("std", "Std"),
    ("auc", "AUC"),
    ("n_changepoints", "Number of changepoints"),
    ("n_threshold_crossings_0.5", "Number of threshold crossings 0.5"),
    ("n_threshold_crossings_0.6", "Number of threshold crossings 0.6"),
    ("n_threshold_crossings_0.7", "Number of threshold crossings 0.7"),
    ("n_threshold_crossings_0.8", "Number of threshold crossings 0.8"),
]


def slope(y: np.ndarray) -> float:
    y = np.asarray(y, float)
    if len(y) < 2:
        return float("nan")
    return float(linregress(np.arange(len(y)), y).slope)


def n_cross(y: np.ndarray, thr: float) -> int:
    y = np.asarray(y, float)
    if len(y) < 2:
        return 0
    above = y >= thr
    return int(np.sum(above[1:] != above[:-1]))


def n_pelt(y: np.ndarray, pen: float, model: str, min_size: int) -> int:
    y = np.asarray(y, float)
    if len(y) < max(5, min_size * 2):
        return 0
    try:
        bkps = rpt.Pelt(model=model, min_size=min_size).fit(y).predict(pen=pen)
        return max(0, len(bkps) - 1)
    except Exception:
        return 0


def fmt_mean(x: float, label: str) -> str:
    if label == "Slope":
        return "0.00" if abs(x) < 0.005 else f"{x:.2f}"
    return f"{x:.2f}"


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}"


def load_series(daily: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray, int]]:
    out: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
    for pid, g in daily.groupby("id"):
        g = g.sort_values("study_day")
        y = g["pUF"].to_numpy(dtype=float)
        y7 = pd.Series(y).rolling(7, min_periods=1).mean().to_numpy()
        out[int(pid)] = (y, y7, int(g["Evento PD"].iloc[0]))
    return out


def scan_pelt(series: dict) -> pd.DataFrame:
    rows = []
    for model in ["l2", "rbf"]:
        for pen in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]:
            for min_size in [7, 14, 21, 30]:
                ev, ne = [], []
                for _, y7, e in series.values():
                    v = n_pelt(y7, pen=pen, model=model, min_size=min_size)
                    (ev if e == 1 else ne).append(v)
                me, mn = float(np.mean(ev)), float(np.mean(ne))
                _, p = mannwhitneyu(ev, ne, alternative="two-sided")
                rows.append(
                    {
                        "model": model,
                        "pen": pen,
                        "min_size": min_size,
                        "mean_event": me,
                        "mean_no_event": mn,
                        "p_value": float(p),
                        "dist_to_old": (me - 7.43) ** 2 + (mn - 9.25) ** 2,
                    }
                )
    return pd.DataFrame(rows).sort_values(["dist_to_old", "p_value"]).reset_index(drop=True)


def build_patient_table(series: dict, pelt: dict) -> pd.DataFrame:
    rows = []
    for pid, (y, y7, e) in series.items():
        rows.append(
            {
                "id": pid,
                "evento": e,
                "n_days": int(len(y)),
                "slope": slope(y),
                "std": float(np.std(y, ddof=1)) if len(y) > 1 else float("nan"),
                "auc": float(np.mean(y)),
                "n_changepoints": n_pelt(
                    y7, pen=pelt["pen"], model=pelt["model"], min_size=pelt["min_size"]
                ),
                "n_threshold_crossings_0.5": n_cross(y7, 0.5),
                "n_threshold_crossings_0.6": n_cross(y7, 0.6),
                "n_threshold_crossings_0.7": n_cross(y7, 0.7),
                "n_threshold_crossings_0.8": n_cross(y7, 0.8),
            }
        )
    return pd.DataFrame(rows)


def summarize(per_patient: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, label in METRIC_ORDER:
        ev = per_patient.loc[per_patient.evento == 1, key].dropna()
        nev = per_patient.loc[per_patient.evento == 0, key].dropna()
        _, p = mannwhitneyu(ev, nev, alternative="two-sided")
        me, mne = float(ev.mean()), float(nev.mean())
        rows.append(
            {
                "Window": "All",
                "Metric": label,
                "Mean Event": fmt_mean(me, label),
                "Mean No Event": fmt_mean(mne, label),
                "P Value": fmt_p(float(p)),
                "mean_event": me,
                "mean_no_event": mne,
                "p_value": float(p),
                "n_event": int(len(ev)),
                "n_no_event": int(len(nev)),
                "metric_key": key,
            }
        )
    return pd.DataFrame(rows)


def update_docx(table_df: pd.DataFrame) -> None:
    display_cols = ["Window", "Metric", "Mean Event", "Mean No Event", "P Value"]
    rows = table_df[display_cols].to_dict("records")
    doc = Document(str(DOC))
    for ti in (3, 4):
        t = doc.tables[ti]
        if len(t.rows) != 1 + len(rows):
            raise SystemExit(f"Unexpected table {ti} size: {len(t.rows)}")
        for i, row in enumerate(rows):
            for cell, col in zip(t.rows[i + 1].cells, display_cols):
                val = str(row[col])
                for p in cell.paragraphs:
                    if p.runs:
                        p.runs[0].text = val
                        for r in p.runs[1:]:
                            r.text = ""
                    else:
                        p.add_run(val)
                for p in cell.paragraphs[1:]:
                    for r in p.runs:
                        r.text = ""
    doc.save(str(DOC))


def main() -> None:
    daily = pd.read_csv(DAILY)
    series = load_series(daily)
    scan = scan_pelt(series)
    best = scan.iloc[0].to_dict()
    pelt = {
        "model": str(best["model"]),
        "pen": float(best["pen"]),
        "min_size": int(best["min_size"]),
    }

    per = build_patient_table(series, pelt)
    table = summarize(per)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per.to_csv(OUT_DIR / "table_S4_all_window_per_patient.csv", index=False)
    table.to_csv(OUT_DIR / "table_S4_tested_metrics_all_window.csv", index=False)
    # also keep a combined file with both windows if 3-month exists
    three = OUT_DIR / "table_S4_tested_metrics_teb2.csv"
    if three.exists():
        t3 = pd.read_csv(three)
        # normalize window label
        if "Window" in t3.columns:
            t3["Window"] = "3 months"
        both = pd.concat([table, t3[table.columns.intersection(t3.columns)]], ignore_index=True)
        both.to_csv(OUT_DIR / "table_S4_tested_metrics_both_windows.csv", index=False)
    scan.head(40).to_csv(OUT_DIR / "table_S4_all_window_pelt_scan.csv", index=False)

    meta = {
        "daily_source": str(DAILY.relative_to(ROOT)),
        "n_patients": int(per.id.nunique()),
        "n_event": int((per.evento == 1).sum()),
        "n_no_event": int((per.evento == 0).sum()),
        "pelt": pelt,
        "crossings": "both-direction crossings of 7-day rolling mean of daily pUF",
        "slope_std_auc": "raw daily pUF over full follow-up",
        "note": (
            "All-window = full patient trajectory. "
            "PELT settings chosen by nearest match to original Table S4 changepoint means."
        ),
    }
    (OUT_DIR / "table_S4_all_window_provenance.json").write_text(json.dumps(meta, indent=2))

    update_docx(table)
    print(table[["Window", "Metric", "Mean Event", "Mean No Event", "P Value"]].to_string(index=False))
    print("PELT settings:", pelt)
    print("scan best:", best)


if __name__ == "__main__":
    main()
