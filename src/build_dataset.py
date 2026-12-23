"""
build_dataset.py - build data/lap_table.csv and data/lap_table_schema.md
from the validated tables inside data/f1.db (read-only; never downloads data).

Cleaning rules follow reference/project1/transform.py:
  1. Keep only Race sessions.
  2. adjusted time = lap_duration + 0.03 * lap_number
  3. Drop null-duration laps, pit-out laps, pit laps, and slow laps
     (adjusted time > 1.07 * driver's median adjusted time in that race).
  4. Join stints to get compound and tyre_age = tyre_age_at_start + lap - lap_start + 1.
  5. Join nearest EARLIER weather sample per session (direction='backward').
  6. Keep dry laps only (SOFT/MEDIUM/HARD compounds and rainfall == 0).
  7. Target delta_s = adj_time_s - driver's median adjusted time in that race.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def _to_bool(series: pd.Series) -> pd.Series:
    """Parse SQLite TEXT/numeric boolean values reliably."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    s = series.astype(str).str.strip().str.lower()
    return s.isin({"1", "1.0", "true", "t", "yes"})


def load_tables(db_path: Path) -> dict[str, pd.DataFrame]:
    """Read validated tables from data/f1.db in read-only mode."""
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found at {db_path}")
    uri = f"file:{db_path.as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        tables = {}
        for name in ("sessions", "laps", "stints", "pit", "weather", "drivers", "counts", "rejected"):
            tables[name] = pd.read_sql_query(f'SELECT * FROM "{name}"', con)
        return tables
    finally:
        con.close()


def _cast_tables(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Convert SQLite TEXT columns into proper numeric, bool, and datetime types."""
    sessions = raw["sessions"].copy()
    sessions["session_key"] = pd.to_numeric(sessions["session_key"], errors="raise").astype(int)
    sessions["year"] = pd.to_numeric(sessions["year"], errors="raise").astype(int)

    laps = raw["laps"].copy()
    for col in ("session_key", "driver_number", "lap_number"):
        laps[col] = pd.to_numeric(laps[col], errors="coerce").astype("Int64")
    laps["lap_duration"] = pd.to_numeric(laps["lap_duration"], errors="coerce")
    laps["is_pit_out_lap"] = _to_bool(laps["is_pit_out_lap"])
    laps["t_start"] = pd.to_datetime(laps["date_start"], utc=True, format="ISO8601", errors="coerce")

    stints = raw["stints"].copy()
    for col in ("session_key", "driver_number", "stint_number", "lap_start", "lap_end"):
        stints[col] = pd.to_numeric(stints[col], errors="coerce").astype("Int64")
    stints["tyre_age_at_start"] = pd.to_numeric(stints["tyre_age_at_start"], errors="coerce").fillna(0).astype(int)
    stints["compound"] = stints["compound"].astype(str).str.strip().str.upper()

    pit = raw["pit"].copy()
    for col in ("session_key", "driver_number", "lap_number"):
        pit[col] = pd.to_numeric(pit[col], errors="coerce").astype("Int64")
    pit["pit_duration"] = pd.to_numeric(pit["pit_duration"], errors="coerce")

    weather = raw["weather"].copy()
    weather["session_key"] = pd.to_numeric(weather["session_key"], errors="coerce").astype("Int64")
    weather["w_time"] = pd.to_datetime(weather["date"], utc=True, format="ISO8601", errors="coerce")
    for col in ("air_temperature", "track_temperature", "humidity", "rainfall"):
        weather[col] = pd.to_numeric(weather[col], errors="coerce")
    weather["rainfall"] = weather["rainfall"].fillna(0).astype(int)

    drivers = raw["drivers"].copy()
    drivers["session_key"] = pd.to_numeric(drivers["session_key"], errors="coerce").astype("Int64")
    drivers["driver_number"] = pd.to_numeric(drivers["driver_number"], errors="coerce").astype("Int64")

    return {
        "sessions": sessions,
        "laps": laps,
        "stints": stints,
        "pit": pit,
        "weather": weather,
        "drivers": drivers,
        "counts": raw["counts"].copy(),
        "rejected": raw["rejected"].copy(),
    }


def join_stints(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Attach stint_number, compound, and tyre_age to each lap."""
    merged = laps.merge(
        stints[["session_key", "driver_number", "stint_number", "compound", "lap_start", "lap_end", "tyre_age_at_start"]],
        on=["session_key", "driver_number"],
        how="left",
    )
    in_stint = (merged["lap_number"] >= merged["lap_start"]) & (merged["lap_number"] <= merged["lap_end"])
    matched = merged[in_stint].copy()
    matched["tyre_age"] = matched["tyre_age_at_start"] + matched["lap_number"] - matched["lap_start"] + 1
    matched = matched.drop_duplicates(["session_key", "driver_number", "lap_number"])
    cols = ["session_key", "driver_number", "lap_number", "stint_number", "compound", "tyre_age"]
    return laps.merge(matched[cols], on=["session_key", "driver_number", "lap_number"], how="left")


def join_earlier_weather(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Attach the nearest EARLIER weather sample inside the same session_key."""
    wx = weather.dropna(subset=["session_key", "w_time"]).copy()
    wx["session_key"] = wx["session_key"].astype(int)
    wx = wx.sort_values(["w_time", "session_key"]).reset_index(drop=True)
    wx_cols = ["session_key", "w_time", "track_temperature", "air_temperature", "humidity", "rainfall"]

    has_t = laps["t_start"].notna()
    left = laps[has_t].copy()
    left["session_key"] = left["session_key"].astype(int)
    left = left.sort_values(["t_start", "session_key"])
    joined = pd.merge_asof(
        left,
        wx[wx_cols],
        left_on="t_start",
        right_on="w_time",
        by="session_key",
        direction="backward",
    )
    no_t = laps[~has_t].copy()
    for c in ("w_time", "track_temperature", "air_temperature", "humidity", "rainfall"):
        no_t[c] = np.nan
    out = pd.concat([joined, no_t], ignore_index=True)
    return out.sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)


def build_lap_table(db_path: Path = config.DB_PATH) -> tuple[pd.DataFrame, dict]:
    """Run the full deterministic ETL cleaning pipeline and return (df, stats)."""
    t = _cast_tables(load_tables(db_path))

    # 1. Race sessions only
    race_sessions = t["sessions"][t["sessions"]["session_name"] == config.SESSION_TYPE].copy()
    race_keys = set(race_sessions["session_key"].astype(int).tolist())
    laps = t["laps"][t["laps"]["session_key"].isin(race_keys)].copy()
    laps["session_key"] = laps["session_key"].astype(int)
    laps["driver_number"] = laps["driver_number"].astype(int)
    laps["lap_number"] = laps["lap_number"].astype(int)

    # Track validation accounting from DB counts table
    counts_df = t["counts"].copy()
    counts_df["session_key"] = pd.to_numeric(counts_df["session_key"], errors="coerce")
    counts_df["received"] = pd.to_numeric(counts_df["received"], errors="coerce").fillna(0).astype(int)
    counts_df["rejected"] = pd.to_numeric(counts_df["rejected"], errors="coerce").fillna(0).astype(int)
    laps_counts = counts_df[(counts_df["table"] == "laps") & (counts_df["session_key"].isin(race_keys))]
    db_laps_received = int(laps_counts["received"].sum())
    db_laps_rejected = int(laps_counts["rejected"].sum())

    # Capture validation rejection reasons for data quality reporting
    rej_df = t["rejected"].copy()
    rej_df["session_key"] = pd.to_numeric(rej_df["session_key"], errors="coerce")
    rej_race_laps = rej_df[(rej_df["table"] == "laps") & (rej_df["session_key"].isin(race_keys))]
    validation_rules = (
        rej_race_laps["rule"].value_counts().to_dict() if not rej_race_laps.empty else {}
    )

    total_validated_laps = int(len(laps))
    removed_counts: dict[str, int] = {}

    # 2. Adjusted time (fuel burn correction assumption)
    laps["adj_time_s"] = laps["lap_duration"] + config.FUEL_CORR_S_PER_LAP * laps["lap_number"]

    # 3. Sequential cleaning rules (each lap attributed to the first rule it fails)
    alive = pd.Series(True, index=laps.index)

    def _drop(mask: pd.Series, rule_name: str) -> None:
        hit = alive & mask
        removed_counts[rule_name] = int(hit.sum())
        alive.loc[hit] = False

    # Rule A: null lap_duration
    _drop(laps["lap_duration"].isna(), "LAP_NULL_DURATION")

    # Rule B: pit-out laps
    _drop(laps["is_pit_out_lap"].astype(bool), "LAP_PIT_OUT")

    # Rule C: pit laps (in-lap/stop recorded in pit table)
    pit_keys = t["pit"][t["pit"]["session_key"].isin(race_keys)][
        ["session_key", "driver_number", "lap_number"]
    ].dropna().drop_duplicates()
    pit_keys = pit_keys.astype(int).assign(_is_pit=True)
    laps = laps.merge(pit_keys, on=["session_key", "driver_number", "lap_number"], how="left")
    is_pit = laps["_is_pit"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    laps = laps.drop(columns=["_is_pit"])
    _drop(pd.Series(is_pit, index=laps.index), "LAP_PIT")

    # Rule D: slow laps (> 1.07 * driver's median adjusted time in that race)
    driver_med_all = (
        laps[alive]
        .groupby(["session_key", "driver_number"])["adj_time_s"]
        .transform("median")
    )
    laps["_med"] = np.nan
    laps.loc[alive, "_med"] = driver_med_all
    _drop(laps["adj_time_s"] > laps["_med"] * config.SLOW_LAP_FACTOR, "LAP_SLOW")
    laps = laps.drop(columns=["_med"])

    clean = laps[alive].copy().reset_index(drop=True)

    # 4. Join stints (compound + tyre age)
    stints = t["stints"][t["stints"]["session_key"].isin(race_keys)].copy()
    clean = join_stints(clean, stints)

    # 5. Join nearest EARLIER weather sample
    weather = t["weather"][t["weather"]["session_key"].isin(race_keys)].copy()
    clean = join_earlier_weather(clean, weather)

    # 6. Keep dry laps only (remove missing/unknown/wet/inter compounds and rainfall > 0)
    alive_dry = pd.Series(True, index=clean.index)

    def _drop_dry(mask: pd.Series, rule_name: str) -> None:
        hit = alive_dry & mask
        removed_counts[rule_name] = int(hit.sum())
        alive_dry.loc[hit] = False

    _drop_dry(clean["compound"].isna(), "LAP_NO_STINT")
    _drop_dry(~clean["compound"].isin(config.DRY_COMPOUNDS), "LAP_WET_OR_UNKNOWN_COMPOUND")
    _drop_dry(clean["rainfall"].fillna(0) > 0, "LAP_RAINFALL")

    final_df = clean[alive_dry].copy().reset_index(drop=True)

    # 7. Attach session and driver metadata
    meta_sessions = race_sessions[["session_key", "year", "meeting_name", "circuit", "country", "date_start"]].rename(
        columns={"date_start": "session_date_start"}
    )
    final_df = final_df.merge(meta_sessions, on="session_key", how="left")

    drv = (
        t["drivers"][t["drivers"]["session_key"].isin(race_keys)]
        .dropna(subset=["session_key", "driver_number"])
        .copy()
    )
    drv["session_key"] = drv["session_key"].astype(int)
    drv["driver_number"] = drv["driver_number"].astype(int)
    drv = drv.drop_duplicates(["session_key", "driver_number"])[
        ["session_key", "driver_number", "name_acronym", "team_name"]
    ].rename(columns={"name_acronym": "driver_code"})
    final_df = final_df.merge(drv, on=["session_key", "driver_number"], how="left")
    final_df["driver_code"] = final_df["driver_code"].fillna(final_df["driver_number"].astype(str))
    final_df["team_name"] = final_df["team_name"].fillna("Unknown")

    # 8. Target: delta_s = adjusted time - driver's median adjusted time in that race
    final_df["driver_median_adj_s"] = final_df.groupby(["session_key", "driver_number"])["adj_time_s"].transform("median")
    final_df["delta_s"] = final_df["adj_time_s"] - final_df["driver_median_adj_s"]

    # Order columns cleanly
    final_df["tyre_age"] = final_df["tyre_age"].astype(int)
    final_df["stint_number"] = final_df["stint_number"].astype(int)
    final_df["rainfall"] = final_df["rainfall"].fillna(0).astype(int)

    ordered_cols = [
        "session_key",
        "year",
        "meeting_name",
        "circuit",
        "country",
        "session_date_start",
        "driver_number",
        "driver_code",
        "team_name",
        "lap_number",
        "stint_number",
        "compound",
        "tyre_age",
        "lap_duration",
        "adj_time_s",
        "driver_median_adj_s",
        "delta_s",
        "track_temperature",
        "air_temperature",
        "humidity",
        "rainfall",
    ]
    final_df = final_df[ordered_cols].sort_values(["session_key", "driver_number", "lap_number"]).reset_index(drop=True)

    # Sanity check accounting: validated = sum(removed_counts) + final_rows
    total_removed = sum(removed_counts.values())
    assert total_validated_laps == total_removed + len(final_df), (
        f"Accounting mismatch: {total_validated_laps} != {total_removed} + {len(final_df)}"
    )

    missing_values = {col: int(cnt) for col, cnt in final_df.isna().sum().items() if cnt > 0}
    compound_counts = {str(k): int(v) for k, v in final_df["compound"].value_counts().items()}
    years = sorted(int(y) for y in final_df["year"].unique().tolist())

    races_count = int(final_df["session_key"].nunique())
    rows_count = int(len(final_df))
    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    dyn_version = f"{today_str}_{rows_count}rows_{races_count}races"

    stats = {
        "db_path": str(db_path.name),
        "dataset_version": dyn_version,
        "db_laps_received": db_laps_received,
        "db_laps_rejected_validation": db_laps_rejected,
        "validation_rules": validation_rules,
        "validated_race_laps": total_validated_laps,
        "removed_per_rule": removed_counts,
        "total_removed_cleaning": total_removed,
        "final_rows": int(len(final_df)),
        "races": int(final_df["session_key"].nunique()),
        "drivers": int(final_df["driver_code"].nunique()),
        "driver_numbers": int(final_df["driver_number"].nunique()),
        "circuits": int(final_df["circuit"].nunique()),
        "years": years,
        "rows_per_year": {str(int(k)): int(v) for k, v in final_df["year"].value_counts().sort_index().items()},
        "compounds": compound_counts,
        "missing_values": missing_values,
        "delta_s": {
            "min": round(float(final_df["delta_s"].min()), 6),
            "max": round(float(final_df["delta_s"].max()), 6),
            "mean": round(float(final_df["delta_s"].mean()), 6),
            "std": round(float(final_df["delta_s"].std()), 6),
            "median": round(float(final_df["delta_s"].median()), 6),
        },
        "columns": list(final_df.columns),
        "dtypes": {col: str(dtype) for col, dtype in final_df.dtypes.items()},
        "group_col": config.GROUP_COL,
        "target_col": config.TARGET_COL,
        "numeric_features": config.NUMERIC_FEATURES,
        "categorical_features": config.CATEGORICAL_FEATURES,
    }
    return final_df, stats


def write_schema_md(stats: dict, path: Path) -> None:
    """Write human-readable schema documentation to data/lap_table_schema.md."""
    role_map = {
        "session_key": "Group key (one race) — used for GroupShuffleSplit",
        "year": "Metadata (season)",
        "meeting_name": "Metadata (Grand Prix name)",
        "circuit": "Categorical feature",
        "country": "Metadata",
        "session_date_start": "Metadata (UTC race start)",
        "driver_number": "Metadata (driver car number)",
        "driver_code": "Metadata (3-letter acronym)",
        "team_name": "Metadata",
        "lap_number": "Numeric feature (also used in fuel correction)",
        "stint_number": "Metadata (stint index in race)",
        "compound": "Categorical feature (SOFT, MEDIUM, HARD)",
        "tyre_age": "Numeric feature (age_at_start + lap - lap_start + 1)",
        "lap_duration": "Raw clean lap time in seconds (not a feature — leaks target)",
        "adj_time_s": "lap_duration + 0.03 * lap_number (not a feature — leaks target)",
        "driver_median_adj_s": "Driver median adjusted time in race (not a feature — leaks target)",
        "delta_s": "TARGET: adj_time_s - driver_median_adj_s (seconds)",
        "track_temperature": "Numeric feature (nearest earlier sample, deg C)",
        "air_temperature": "Numeric feature (nearest earlier sample, deg C)",
        "humidity": "Numeric feature (nearest earlier sample, %)",
        "rainfall": "Filter column (0 = dry for all kept rows)",
    }

    lines = [
        "# `data/lap_table.csv` Schema",
        "",
        f"- **Dataset version:** `{stats['dataset_version']}`",
        f"- **Source:** `data/{stats['db_path']}` (validated Race rows only, dry laps)",
        f"- **Final rows:** {stats['final_rows']:,}",
        f"- **Races (`session_key`):** {stats['races']}",
        f"- **Drivers (`driver_code`):** {stats['drivers']} ({stats['driver_numbers']} car numbers)",
        f"- **Years:** {', '.join(str(y) for y in stats['years'])}",
        f"- **Group column:** `{stats['group_col']}`",
        f"- **Target column:** `{stats['target_col']}`",
        "",
        "## Cleaning Accounting",
        "",
        "| Stage / Rule | Rows |",
        "|---|---:|",
        f"| DB laps received (Race sessions) | {stats['db_laps_received']:,} |",
        f"| DB validation rejected | {stats['db_laps_rejected_validation']:,} |",
        f"| Validated Race laps entered cleaning | {stats['validated_race_laps']:,} |",
    ]
    for rule, cnt in stats["removed_per_rule"].items():
        lines.append(f"| Removed: `{rule}` | {cnt:,} |")
    lines.append(f"| **Final rows kept** | **{stats['final_rows']:,}** |")
    lines.extend([
        "",
        "## Columns",
        "",
        "| Column | Dtype | Missing | Role |",
        "|---|---|---:|---|",
    ])
    for col in stats["columns"]:
        miss = stats["missing_values"].get(col, 0)
        lines.append(f"| `{col}` | `{stats['dtypes'][col]}` | {miss:,} | {role_map.get(col, 'Metadata')} |")

    d = stats["delta_s"]
    lines.extend([
        "",
        "## Target (`delta_s`) Summary",
        "",
        f"- min: `{d['min']:.4f}` s",
        f"- max: `{d['max']:.4f}` s",
        f"- mean: `{d['mean']:.4f}` s",
        f"- std: `{d['std']:.4f}` s",
        f"- median: `{d['median']:.4f}` s",
        "",
        "## Compounds",
        "",
    ])
    for comp, cnt in stats["compounds"].items():
        lines.append(f"- `{comp}`: {cnt:,} laps")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    prev_races = None
    if config.BUILD_STATS_PATH.exists():
        try:
            prev_races = int(json.loads(config.BUILD_STATS_PATH.read_text(encoding="utf-8")).get("races", 0))
        except Exception:
            prev_races = None

    df, stats = build_lap_table(config.DB_PATH)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.LAP_TABLE_PATH, index=False)
    write_schema_md(stats, config.SCHEMA_PATH)
    config.BUILD_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    new_races = (stats["races"] - prev_races) if prev_races is not None else stats["races"]
    print("=== Dataset Build Complete ===")
    print(f"Dataset version:                  {stats['dataset_version']}")
    print(f"New races vs previous build:      {new_races}")
    print(f"DB laps received (Race sessions): {stats['db_laps_received']}")
    print(f"DB validation rejected:           {stats['db_laps_rejected_validation']}")
    print(f"Validated Race laps:              {stats['validated_race_laps']}")
    print("Rows removed per cleaning rule:")
    for rule, cnt in stats["removed_per_rule"].items():
        print(f"  {rule:30s} {cnt}")
    print(f"Final rows:   {stats['final_rows']}")
    print(f"Races:        {stats['races']}")
    print(f"Drivers:      {stats['drivers']} ({stats['driver_numbers']} car numbers)")
    print(f"Years:        {stats['years']}")
    print(f"Missing vals: {stats['missing_values']}")
    d = stats["delta_s"]
    print(f"delta_s:      min={d['min']:.4f}, max={d['max']:.4f}, mean={d['mean']:.4f}, std={d['std']:.4f}")
    print(f"Wrote {config.LAP_TABLE_PATH}, {config.SCHEMA_PATH}, {config.BUILD_STATS_PATH}")


if __name__ == "__main__":
    main()
