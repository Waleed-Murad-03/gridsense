"""The model gate as a function: given the evidence about a challenger, pass or fail, with reasons.

Written rule (brief section 8.1; MODEL_CARD.md section 12; numbers in services/forecast/gate.toml).
A challenger passes only if ALL of these hold:
  1. it was scored on the fixed, versioned holdout named in gate.toml (dates + label + holdout id)
  2. on that holdout it is better than the champion by at least delta:
         WAPE_new <= (1 - delta) * WAPE_champion
  3. extra rule: its hold-back copy also beats Ridge trained on the same data
  4. sanity: its forecasts have 24 values, none missing, none negative, on the holdout AND on the
     edge cases (first window after a gap, a holiday, the hottest day)
  5. it meets the speed and size budgets
  6. its training run, data version and code commit are recorded in MLflow

This module only decides. Collecting the evidence (scoring, timing) is in app/registry/evaluate.py,
and moving the aliases is in app/registry/registry.py.
"""
import hashlib
import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

GATE_FILE = Path(__file__).resolve().parents[2] / "gate.toml"      # services/forecast/gate.toml
HORIZON_HOURS = 24


@dataclass(frozen=True)
class EdgeCase:
    name: str
    day_ist: str
    feeders: tuple[str, ...]        # empty = every feeder with a complete window that day
    why: str


@dataclass(frozen=True)
class GateConfig:
    registered_model: str
    holdout_first_day_ist: str
    holdout_last_day_ist: str
    holdout_version: str
    delta: float
    must_beat_ridge: bool
    max_inference_ms: float
    max_model_mb: float
    edge_cases: tuple[EdgeCase, ...] = ()

    @classmethod
    def load(cls, path: Path = GATE_FILE) -> "GateConfig":
        with open(path, "rb") as f:
            c = tomllib.load(f)
        return cls(registered_model=c["registered_model"],
                   holdout_first_day_ist=c["holdout"]["first_day_ist"],
                   holdout_last_day_ist=c["holdout"]["last_day_ist"],
                   holdout_version=c["holdout"]["version"],
                   delta=float(c["wape"]["delta"]),
                   must_beat_ridge=bool(c["wape"]["must_beat_ridge"]),
                   max_inference_ms=float(c["speed"]["max_inference_ms"]),
                   max_model_mb=float(c["size"]["max_model_mb"]),
                   edge_cases=tuple(EdgeCase(e["name"], e["day_ist"], tuple(e.get("feeders", [])), e.get("why", ""))
                                    for e in c.get("edge_cases", [])))


def holdout_id(cfg: GateConfig, data_file: Path) -> str:
    """The holdout's version: a hash of its two dates and of the data file it is scored on.
    The same dates on changed data give a different id, so an old gate result cannot be reused."""
    data_hash = hashlib.sha256(Path(data_file).read_bytes()).hexdigest()
    key = f"{cfg.holdout_first_day_ist}|{cfg.holdout_last_day_ist}|{data_hash}"
    return f"{cfg.holdout_version}@{hashlib.sha256(key.encode()).hexdigest()[:12]}"


@dataclass
class Evidence:
    """Everything the gate looks at for one challenger."""
    holdout_version: str | None     # the holdout label the scores below are on
    holdout_id: str | None          # holdout_id(): label + hash of the dates and the data file
    holdout_wape: float | None      # the challenger's hold-back copy on the holdout, percent
    ridge_wape: float | None        # Ridge trained on the same data, same holdout, percent
    champion_wape: float | None     # the champion's reference WAPE on the same holdout, percent
    predictions_kw: np.ndarray      # the challenger's forecasts on the holdout, shape (days x feeders, 24)
    inference_ms: float             # model only, 12 feeders x 24 h, median
    model_bytes: int                # size of model.pt
    training_run_id: str | None = None
    data_version: str | None = None
    git_commit: str | None = None
    edge_case_predictions_kw: dict[str, np.ndarray] = field(default_factory=dict)   # edge case name -> forecasts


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


def _bad_values(p: np.ndarray) -> tuple[int, int]:
    """(missing or not-a-number values, negative values)."""
    missing = int(np.size(p) - np.isfinite(p).sum())
    return missing, int((p[np.isfinite(p)] < 0).sum())


def _good_shape(p: np.ndarray) -> bool:
    return p.ndim == 2 and p.shape[0] > 0 and p.shape[1] == HORIZON_HOURS


def check_gate(e: Evidence, cfg: GateConfig) -> GateResult:
    r = GateResult()
    add = lambda name, ok, detail: r.checks.append(Check(name, bool(ok), detail))

    # 1. the fixed, versioned holdout
    add("holdout", e.holdout_version == cfg.holdout_version and bool(e.holdout_id),
        f"scored on {e.holdout_version!r} (id {e.holdout_id or 'missing'}), gate needs {cfg.holdout_version!r}")

    # 2. better than the champion by at least delta: WAPE_new <= (1 - delta) * WAPE_champion
    if not _number(e.holdout_wape):
        add("vs_champion", False, "holdout WAPE is missing")
    elif not _number(e.champion_wape):
        add("vs_champion", False, "the champion has no reference WAPE on this holdout")
    else:
        limit = (1 - cfg.delta) * e.champion_wape
        add("vs_champion", e.holdout_wape <= limit + 1e-12,
            f"challenger {e.holdout_wape:.3f}% vs champion {e.champion_wape:.3f}%: needs <= {limit:.3f}% "
            f"((1 - {cfg.delta:g}) x champion)")

    # 3. extra rule: beats Ridge
    if not cfg.must_beat_ridge:
        add("beats_ridge", True, "not required by gate.toml")
    elif not (_number(e.holdout_wape) and _number(e.ridge_wape)):
        add("beats_ridge", False, "holdout WAPE or Ridge WAPE is missing")
    else:
        add("beats_ridge", e.holdout_wape < e.ridge_wape,
            f"challenger {e.holdout_wape:.3f}% vs Ridge {e.ridge_wape:.3f}% (must be lower)")

    # 4. sanity on the holdout: 24 values per forecast, none missing, none negative
    p = np.asarray(e.predictions_kw, dtype=float)
    add("forecast_shape", _good_shape(p),
        f"{p.shape[0]} forecasts x {HORIZON_HOURS} hours" if _good_shape(p)
        else f"shape {p.shape}, needs (n > 0, {HORIZON_HOURS})")
    missing, negative = _bad_values(p)
    add("no_missing_values", missing == 0, f"{missing} missing or not-a-number values")
    add("no_negative_values", negative == 0, f"{negative} negative values")

    # 4b. sanity on the edge cases: present, 24 values, finite and not negative
    problems, shown = [], []
    for case in cfg.edge_cases:
        q = e.edge_case_predictions_kw.get(case.name)
        if q is None:
            problems.append(f"{case.name}: not evaluated")
            continue
        q = np.asarray(q, dtype=float)
        m, n = _bad_values(q)
        if not _good_shape(q) or m or n:
            problems.append(f"{case.name} ({case.day_ist}): shape {q.shape}, {m} missing, {n} negative")
        else:
            shown.append(f"{case.name} {q.shape[0]}x{HORIZON_HOURS} ok")
    add("edge_cases", not problems, "; ".join(problems) if problems else ("; ".join(shown) or "none configured"))

    # 5. speed and size budgets
    add("speed_budget", _number(e.inference_ms) and e.inference_ms <= cfg.max_inference_ms,
        f"{e.inference_ms:.1f} ms for 12 feeders x 24 h (budget {cfg.max_inference_ms:.0f} ms)")
    mb = e.model_bytes / 1e6
    add("size_budget", 0 < e.model_bytes <= cfg.max_model_mb * 1e6,
        f"model.pt {mb:.2f} MB (budget {cfg.max_model_mb:.1f} MB)")

    # 6. recorded in MLflow
    recorded = {"training run": e.training_run_id, "data version": e.data_version, "code commit": e.git_commit}
    missing_records = [k for k, v in recorded.items() if not v]
    add("recorded_in_mlflow", not missing_records,
        "training run, data version and code commit recorded" if not missing_records
        else f"missing: {', '.join(missing_records)}")
    return r
