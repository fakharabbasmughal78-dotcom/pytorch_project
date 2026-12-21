# `data/lap_table.csv` Schema

- **Dataset version:** `f1_db_dry_race_v1`
- **Source:** `data/f1.db` (validated Race rows only, dry laps)
- **Final rows:** 65,804
- **Races (`session_key`):** 70
- **Drivers (`driver_code`):** 30 (32 car numbers)
- **Years:** 2024, 2025, 2026
- **Group column:** `session_key`
- **Target column:** `delta_s`

## Cleaning Accounting

| Stage / Rule | Rows |
|---|---:|
| DB laps received (Race sessions) | 79,801 |
| DB validation rejected | 112 |
| Validated Race laps entered cleaning | 79,689 |
| Removed: `LAP_NULL_DURATION` | 240 |
| Removed: `LAP_PIT_OUT` | 2,523 |
| Removed: `LAP_PIT` | 2,306 |
| Removed: `LAP_SLOW` | 6,143 |
| Removed: `LAP_NO_STINT` | 0 |
| Removed: `LAP_WET_OR_UNKNOWN_COMPOUND` | 2,350 |
| Removed: `LAP_RAINFALL` | 323 |
| **Final rows kept** | **65,804** |

## Columns

| Column | Dtype | Missing | Role |
|---|---|---:|---|
| `session_key` | `int64` | 0 | Group key (one race) — used for GroupShuffleSplit |
| `year` | `int64` | 0 | Metadata (season) |
| `meeting_name` | `str` | 0 | Metadata (Grand Prix name) |
| `circuit` | `str` | 0 | Categorical feature |
| `country` | `str` | 0 | Metadata |
| `session_date_start` | `str` | 0 | Metadata (UTC race start) |
| `driver_number` | `int64` | 0 | Metadata (driver car number) |
| `driver_code` | `str` | 0 | Metadata (3-letter acronym) |
| `team_name` | `str` | 0 | Metadata |
| `lap_number` | `int64` | 0 | Numeric feature (also used in fuel correction) |
| `stint_number` | `int64` | 0 | Metadata (stint index in race) |
| `compound` | `str` | 0 | Categorical feature (SOFT, MEDIUM, HARD) |
| `tyre_age` | `int64` | 0 | Numeric feature (age_at_start + lap - lap_start + 1) |
| `lap_duration` | `float64` | 0 | Raw clean lap time in seconds (not a feature — leaks target) |
| `adj_time_s` | `float64` | 0 | lap_duration + 0.03 * lap_number (not a feature — leaks target) |
| `driver_median_adj_s` | `float64` | 0 | Driver median adjusted time in race (not a feature — leaks target) |
| `delta_s` | `float64` | 0 | TARGET: adj_time_s - driver_median_adj_s (seconds) |
| `track_temperature` | `float64` | 18 | Numeric feature (nearest earlier sample, deg C) |
| `air_temperature` | `float64` | 18 | Numeric feature (nearest earlier sample, deg C) |
| `humidity` | `float64` | 18 | Numeric feature (nearest earlier sample, %) |
| `rainfall` | `int64` | 0 | Filter column (0 = dry for all kept rows) |

## Target (`delta_s`) Summary

- min: `-26.8900` s
- max: `19.4870` s
- mean: `0.1070` s
- std: `1.0591` s
- median: `0.0000` s

## Compounds

- `HARD`: 30,616 laps
- `MEDIUM`: 24,339 laps
- `SOFT`: 10,849 laps
