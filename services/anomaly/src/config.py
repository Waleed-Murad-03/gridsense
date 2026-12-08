"""Shared configuration for anomaly feature engineering and model evaluation."""

from pathlib import Path

AS_OF = "2024-09-30"
JUNE_FORWARD_CUTOFF = "2024-06-30"
TEMPORAL_HOLDOUT_CUTOFF = "2024-08-10"
RANDOM_SEED = 42
K_VALUES = (20, 30, 50)
RANDOM_EXPLORATION_COUNT = 5

ISOLATION_FOREST_SEEDS = tuple(range(42, 52))
ISOLATION_FOREST_ESTIMATORS = 500
ISOLATION_FOREST_MAX_SAMPLES = 256
LOF_NEIGHBORS = {"household": 20, "commercial": 15, "industrial": 10}
LOGISTIC_C_VALUES = (0.03, 0.1, 0.3, 1.0)
RANDOM_FOREST_ESTIMATORS = 500
RANDOM_FOREST_MAX_DEPTH = 3
RANDOM_FOREST_MIN_SAMPLES_LEAF = 3

UNSUPERVISED_FEATURES = (
    "mean_kwh",
    "load_factor",
    "night_day_ratio",
    "night_day_ratio_weekday",
    "night_day_ratio_weekend",
    "zero_share",
    "zero_streak_max",
    "silent_days",
    "step_stat",
    "week_change",
    "peer_z",
    "feeder_corr",
    "temp_sensitivity",
    "energy_balance_gap",
)
LOG1P_FEATURES = ("mean_kwh", "zero_streak_max", "silent_days")
SUPERVISED_FEATURES = (
    "step_stat",
    "zero_share",
    "night_day_ratio_weekday",
    "feeder_corr",
    "peer_z",
)
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75)
DEFAULT_SUPERVISED_WEIGHT = 0.5
INDUSTRIAL_SUPERVISED_WEIGHT = 0.0
CV_SPLITS = 5
CV_REPEATS = 20
MODEL_VERSION = "0.1.0"

ANOMALY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKING_URI = f"sqlite:///{(ANOMALY_ROOT / 'mlflow.db').as_posix()}"
REPO_ROOT = ANOMALY_ROOT.parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed" / "anomaly"
SCORES_DIR = PROCESSED_DIR / "scores"
MLFLOW_DIR = ANOMALY_ROOT / "mlruns"
MLFLOW_EXPERIMENT = "gridsense-anomaly"
