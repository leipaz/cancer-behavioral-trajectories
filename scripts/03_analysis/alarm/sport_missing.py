"""practiced_sport counts only when some activity was recorded.

The flag is derived from the activity durations (1 when the activity reaches
900 s, else 0), but a 0 was also stored when no activity was recorded at all.
A stored value counts as observed when at least one activity_* column of that
user-day has a value in the daily file (activity_walking, activity_running,
activity_vehicle), as stored, before the VQ-VAE range filter. Otherwise the
flag is missing.

The flag does not have to match the coverage of activity_walking after the
VQ-VAE filter: it can come from running, and walking outside 120-15000 s is
still a recorded activity.

Every stored 1 has a recorded activity, so this rule only blanks default zeros.
The VQ-VAE a0 reads a missing cell as 0, so the model input, and the frozen
alarm, are unchanged by the rule.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from vqvae.data import aggregate_duplicate_user_days, load_daily_summary

SPORT_RULE = "practiced_sport_counts_only_when_any_activity_recorded"
# Kept for callers that feed the alarm; the rule is the same.
ALARM_SPORT_RULE = SPORT_RULE


def activity_columns(path: Path) -> list[str]:
    cols = [c for c in pd.read_csv(path, nrows=0).columns if c.startswith("activity_")]
    if not cols:
        raise RuntimeError(f"no activity_* columns in {path}")
    return cols


def sport_without_activity_user_days(path: Path) -> pd.DataFrame:
    """User-days with no value in any activity_* column (raw daily file)."""
    acts = activity_columns(path)
    raw = pd.read_csv(path, usecols=["user", "date_time", *acts], low_memory=False)
    raw["user"] = pd.to_numeric(raw["user"], errors="coerce").astype("int64")
    raw["date_time"] = pd.to_datetime(raw["date_time"]).dt.normalize()
    for col in acts:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    has_activity = raw[acts].notna().any(axis=1).groupby([raw["user"], raw["date_time"]]).any()
    none = ~has_activity
    return none[none].reset_index()[["user", "date_time"]]


# Backwards-compatible name used by checks.
erroneous_sport_user_days = sport_without_activity_user_days


def apply_sport_rule(daily: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Set practiced_sport to NaN on user-days with no recorded activity."""
    out = daily.copy()
    out["user"] = pd.to_numeric(out["user"], errors="coerce").astype("int64")
    out["date_time"] = pd.to_datetime(out["date_time"]).dt.normalize()
    keys = sport_without_activity_user_days(path)
    keys["no_activity"] = True
    marked = out.merge(keys, on=["user", "date_time"], how="left")
    if len(marked) != len(out):
        raise RuntimeError("sport merge changed the number of daily rows")
    sport = pd.to_numeric(marked["practiced_sport"], errors="coerce").to_numpy(dtype=float)
    hit = marked["no_activity"].eq(True).to_numpy()
    if np.any(sport[hit] == 1):
        raise RuntimeError("a stored practiced_sport 1 has no recorded activity")
    sport[hit] = np.nan
    out["practiced_sport"] = sport
    return out


def load_daily_for_missingness(path: Path) -> pd.DataFrame:
    """Daily table after the VQ-VAE range filter, with the practiced_sport rule."""
    daily = aggregate_duplicate_user_days(load_daily_summary(path))
    daily["date_time"] = pd.to_datetime(daily["date_time"]).dt.normalize()
    return apply_sport_rule(daily, path)


def load_daily_for_alarm(path: Path) -> pd.DataFrame:
    """Same table for anything that feeds the frozen alarm (the rule keeps every stored 1)."""
    return load_daily_for_missingness(path)
