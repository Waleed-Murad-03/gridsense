"""The model gate as a function: given the evidence about a challenger, pass or fail, with reasons.

Written rule (MODEL_CARD.md section 12; numbers in services/forecast/gate.toml). A challenger
passes only if ALL of these hold:
  1. it was scored on the fixed holdout named in gate.toml
  2. its hold-back copy (same settings, trained without the holdout weeks) beats Ridge on the holdout
  3. its holdout WAPE is at most `max_points_worse_than_champion` WAPE points above the champion's
  4. its forecasts have 24 values per day, none missing and none negative
  5. it is fast enough and small enough (speed and size budgets)
  6. its training run, data version and git commit are recorded in MLflow

This module only decides. Collecting the evidence (scoring, timing) is in app/registry/evaluate.py,
and moving the aliases is in app/registry/registry.py.
"""
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GATE_FILE = Path(__file__).resolve().parents[2] / "gate.toml"      # services/forecast/gate.toml
HORIZON_HOURS = 24


@dataclass(frozen=True)
class GateConfig:
    registered_model: str
    holdout_first_day_ist: str
    holdout_last_day_ist: str
    holdout_version: str
    max_points_worse_than_champion: float
    must_beat_ridge: bool
    max_inference_ms: float
    max_model_mb: float

    @classmethod
    def load(cls, path: Path = GATE_FILE) -> "GateConfig":
        with open(path, "rb") as f:
            c = tomllib.load(f)
        return cls(registered_model=c["registered_model"],
                   holdout_first_day_ist=c["holdout"]["first_day_ist"],
                   holdout_last_day_ist=c["holdout"]["last_day_ist"],
                   holdout_version=c["holdout"]["version"],
                   max_points_worse_than_champion=float(c["wape"]["max_points_worse_than_champion"]),
                   must_beat_ridge=bool(c["wape"]["must_beat_ridge"]),
                   max_inference_ms=float(c["speed"]["max_inference_ms"]),
                   max_model_mb=float(c["size"]["max_model_mb"]))


@dataclass
class Evidence:
    """Everything the gate looks at for one challenger."""
    holdout_version: str | None     # which holdout the scores below are on
    holdout_wape: float | None      # the challenger's hold-back copy on the holdout, percent
    ridge_wape: float | None        # Ridge trained on the same data, same holdout, percent
    champion_wape: float | None     # the champion's reference WAPE on the same holdout, percent
    predictions_kw: np.ndarray      # the challenger's forecasts on the holdout, shape (days x feeders, 24)
    inference_ms: float             # model only, 12 feeders x 24 h, median
    model_bytes: int                # size of model.pt
    training_run_id: str | None = None
    data_version: str | None = None
    git_commit: str | None = None


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


@dataclass
class GateResult:
    checks: list[Check] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.ok for c in self.checks)

    @property
    def reasons(self) -> list[str]:
        """Why it failed (empty when it passed)."""
        return [f"{c.name}: {c.detail}" for c in self.checks if not c.ok]

    def report(self) -> str:
        lines = [f"GATE {'PASS' if self.passed else 'FAIL'}"]
        lines += [f"  [{'ok' if c.ok else 'FAIL'}] {c.name}: {c.detail}" for c in self.checks]
        return "\n".join(lines)


def _number(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def check_gate(e: Evidence, cfg: GateConfig) -> GateResult:
    r = GateResult()
    add = lambda name, ok, detail: r.checks.append(Check(name, bool(ok), detail))

    # 1. the fixed holdout
    add("holdout", e.holdout_version == cfg.holdout_version,
        f"scored on {e.holdout_version!r}, gate needs {cfg.holdout_version!r}")

    # 2. beats Ridge
    if not cfg.must_beat_ridge:
        add("beats_ridge", True, "not required by gate.toml")
    elif not (_number(e.holdout_wape) and _number(e.ridge_wape)):
        add("beats_ridge", False, "holdout WAPE or Ridge WAPE is missing")
    else:
        add("beats_ridge", e.holdout_wape < e.ridge_wape,
            f"challenger {e.holdout_wape:.3f}% vs Ridge {e.ridge_wape:.3f}% (must be lower)")

    # 3. not worse than the champion by more than the margin
    margin = cfg.max_points_worse_than_champion
    if not _number(e.holdout_wape):
        add("vs_champion", False, "holdout WAPE is missing")
    elif not _number(e.champion_wape):
        add("vs_champion", False, "the champion has no reference WAPE on this holdout")
    else:
        gap = e.holdout_wape - e.champion_wape
        add("vs_champion", gap <= margin + 1e-12,
            f"challenger {e.holdout_wape:.3f}% vs champion {e.champion_wape:.3f}% "
            f"({gap:+.3f} points; allowed at most +{margin:.2f})")

    # 4. sanity: 24 values per forecast, none missing, none negative
    p = np.asarray(e.predictions_kw, dtype=float)
    if p.ndim != 2 or p.shape[0] == 0 or p.shape[1] != HORIZON_HOURS:
        add("forecast_shape", False, f"shape {p.shape}, needs (n > 0, {HORIZON_HOURS})")
    else:
        add("forecast_shape", True, f"{p.shape[0]} forecasts x {HORIZON_HOURS} hours")
    missing = int(np.size(p) - np.isfinite(p).sum())
    add("no_missing_values", missing == 0, f"{missing} missing or not-a-number values")
    negative = int((p[np.isfinite(p)] < 0).sum())
    add("no_negative_values", negative == 0, f"{negative} negative values")

    # 5. speed and size budgets
    add("speed_budget", _number(e.inference_ms) and e.inference_ms <= cfg.max_inference_ms,
        f"{e.inference_ms:.1f} ms for 12 feeders x 24 h (budget {cfg.max_inference_ms:.0f} ms)")
    mb = e.model_bytes / 1e6
    add("size_budget", 0 < e.model_bytes <= cfg.max_model_mb * 1e6,
        f"model.pt {mb:.2f} MB (budget {cfg.max_model_mb:.1f} MB)")

    # 6. recorded in MLflow
    recorded = {"training run": e.training_run_id, "data version": e.data_version, "git commit": e.git_commit}
    missing_records = [k for k, v in recorded.items() if not v]
    add("recorded_in_mlflow", not missing_records,
        "training run, data version and git commit recorded" if not missing_records
        else f"missing: {', '.join(missing_records)}")
    return r
