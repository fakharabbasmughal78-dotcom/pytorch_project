"""
config.py - single source of truth for paths, seeds, cleaning rules,
feature definitions, MLflow settings, and Optuna search space.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "f1.db"
LAP_TABLE_PATH = DATA_DIR / "lap_table.csv"
SCHEMA_PATH = DATA_DIR / "lap_table_schema.md"
BUILD_STATS_PATH = DATA_DIR / "build_stats.json"

OUTPUTS_DIR = ROOT / "outputs"
PUBLIC_DIR = ROOT / "public"
PUBLIC_DATA_DIR = PUBLIC_DIR / "data"

PREPROCESSOR_PATH = OUTPUTS_DIR / "preprocessor.joblib"
BATCH_TRACE_PATH = OUTPUTS_DIR / "batch_trace.json"
SPLITS_PATH = OUTPUTS_DIR / "splits.json"
TUNING_SUMMARY_PATH = OUTPUTS_DIR / "tuning_summary.json"
TEST_GUARD_PATH = OUTPUTS_DIR / "test_eval_guard.json"
TEST_RESULTS_PATH = OUTPUTS_DIR / "test_results.json"
OVERFIT_SUMMARY_PATH = OUTPUTS_DIR / "overfit_summary.json"

# Reproducibility
SEED = 42
NUM_WORKERS = 0
DATASET_VERSION = "f1_db_dry_race_v1"

# Project 1 integration & update safety (overridable via environment variables)
PROJECT1_DIR = Path(os.environ.get("PROJECT1_DIR", r"C:\Users\Fakhar abbas\OneDrive\Desktop\f1-strategy-lab"))
PROJECT1_PYTHON = Path(os.environ.get("PROJECT1_PYTHON", str(PROJECT1_DIR / "venv" / "Scripts" / "python.exe")))
PROJECT1_DB = Path(os.environ.get("PROJECT1_DB", str(PROJECT1_DIR / "data" / "f1.db")))
MAX_REGRESSION = float(os.environ.get("MAX_REGRESSION", "0.05"))
UPDATE_COOLDOWN_S = int(os.environ.get("UPDATE_COOLDOWN_S", "120"))
LOGS_DIR = ROOT / "logs"
BACKUP_DIR = DATA_DIR / "backup"


def get_dataset_version() -> str:
    """Return dynamic dataset_version (date + row count + race count) from build_stats.json."""
    if BUILD_STATS_PATH.exists():
        try:
            stats = json.loads(BUILD_STATS_PATH.read_text(encoding="utf-8"))
            if "dataset_version" in stats and stats["dataset_version"] != DATASET_VERSION:
                return str(stats["dataset_version"])
            today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
            return f"{today}_{stats.get('final_rows', 0)}rows_{stats.get('races', 0)}races"
        except Exception:
            pass
    return DATASET_VERSION

# Cleaning thresholds (matching reference/project1/config.py)
SESSION_TYPE = "Race"
FUEL_CORR_S_PER_LAP = 0.03   # assumed time gained per lap as fuel burns off
SLOW_LAP_FACTOR = 1.07       # drop laps with adj_time > factor * driver median
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")

# Split configuration (whole races via GroupShuffleSplit)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
GROUP_COL = "session_key"
TARGET_COL = "delta_s"

# Real feature columns in data/lap_table.csv
NUMERIC_FEATURES = [
    "tyre_age",
    "lap_number",
    "track_temperature",
    "air_temperature",
    "humidity",
]
CATEGORICAL_FEATURES = [
    "compound",
    "circuit",
]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Training defaults
HUBER_DELTA = 1.0
MAX_EPOCHS = 60
EARLY_STOP_PATIENCE = 8
LR_SCHEDULER_PATIENCE = 3
LR_SCHEDULER_FACTOR = 0.5
DEFAULT_TRIALS = 30
OVERFIT_RUN_EPOCHS = 35

# Optuna search space (also exported verbatim to the dashboard)
SEARCH_SPACE = {
    "lr": {"type": "loguniform", "low": 1e-4, "high": 1e-2},
    "n_layers": {"type": "int", "low": 1, "high": 3},
    "units": {"type": "categorical", "choices": [32, 64, 128, 256]},
    "dropout": {"type": "float", "low": 0.0, "high": 0.5},
    "weight_decay": {"type": "loguniform", "low": 1e-6, "high": 1e-2},
    "batch_size": {"type": "categorical", "choices": [64, 128, 256]},
    "optimizer": {"type": "categorical", "choices": ["Adam", "AdamW"]},
}

# MLflow configuration (SQLite backend)
MLFLOW_DB_PATH = ROOT / "mlflow.db"
MLFLOW_TRACKING_URI = f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
MLFLOW_EXPERIMENT = "f1-tyre-degradation"
MLFLOW_ARTIFACT_DIR = ROOT / "mlartifacts"

# Physical input bounds for prediction validation
PREDICT_BOUNDS = {
    "tyre_age": (1, 70),
    "lap_number": (1, 100),
    "track_temperature": (-5.0, 80.0),
    "air_temperature": (-5.0, 60.0),
    "humidity": (0.0, 100.0),
}
