#!/usr/bin/env python3
"""Export a practiced_sport validity mask, row by row, for a DB1 daily file.

practiced_sport is derived from the activity durations. A stored value (0 or 1)
counts as observed when at least one activity_* column of that row has a value
(activity_walking, activity_running, activity_vehicle), as stored in the daily
file. When no activity_* column has a value, the flag was filled by default and
is missing.

Output: one row per row of the input file, same order, keyed by user and date_time:
  practiced_sport           stored value (unchanged)
  practiced_sport_is_valid  1 if the stored value counts as observed, else 0
  practiced_sport_valid     stored value where valid, NaN where not
  reason                    valid / no_activity_recorded

Usage:
  python export_practiced_sport_mask.py [input_csv] [output_csv]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_IN = ROOT / "data/daily_summaries/DB1/daily_summary_checked_DB1filt.csv"
DEFAULT_OUT = ROOT / "data/daily_summaries/DB1/practiced_sport_mask.csv"


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IN
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT

    raw = pd.read_csv(src, low_memory=False)
    activity_cols = [c for c in raw.columns if c.startswith("activity_")]
    if not activity_cols:
        raise SystemExit("no activity_* columns in the input")
    keys = pd.DataFrame({
        "user": pd.to_numeric(raw["user"], errors="coerce").astype("int64"),
        "day": pd.to_datetime(raw["date_time"]).dt.normalize(),
    })
    if keys.duplicated().any():
        raise SystemExit("input has duplicate user-days; the mask is defined per user-day")

    stored = pd.to_numeric(raw["practiced_sport"], errors="coerce")
    activity = raw[activity_cols].apply(pd.to_numeric, errors="coerce")
    valid = activity.notna().any(axis=1).to_numpy()

    out = pd.DataFrame({
        "user": raw["user"],
        "date_time": raw["date_time"],
        "practiced_sport": stored,
        "practiced_sport_is_valid": valid.astype(int),
        "practiced_sport_valid": stored.where(valid),
        "reason": np.where(valid, "valid", "no_activity_recorded"),
    })

    if not np.array_equal(out.loc[valid, "practiced_sport_valid"].to_numpy(float), out.loc[valid, "practiced_sport"].to_numpy(float)):
        raise SystemExit("valid values changed")

    out.to_csv(dst, index=False)
    print(f"activity columns: {activity_cols}")
    print(f"wrote {dst} ({len(out)} rows)")
    print(out["reason"].value_counts().to_string())
    print(pd.crosstab(out["practiced_sport"], out["practiced_sport_is_valid"], margins=True).to_string())


if __name__ == "__main__":
    main()
