"""/api/v1/forecast routes (contracts/api/forecast.yaml).

Plain `def` (not async): running the model is CPU work, so FastAPI runs these in its
thread pool instead of blocking the event loop.
"""
from typing import Literal

from fastapi import APIRouter, Depends, Query, Request

from app.api import deps
from app.core.auth import User, require_roles
from app.core.errors import APIError
from app.schemas import Accuracy, ErrorBody, Forecast, ForecastSummary, Point, Score, SummaryItem, Unavailable
from app.services.inference import MissingDataError

router = APIRouter(prefix="/api/v1/forecast", tags=["forecast"])
ERRORS = {code: {**r, "model": ErrorBody} for code, r in deps.ERROR_RESPONSES.items()}
HORIZON_MAX = 24


def _forecast_rows(request: Request, feeder_id: str):
    forecaster, repo, t = deps.forecaster(request), deps.repository(request), deps.as_of(request)
    model_input = repo.model_input(feeder_id, t, int(forecaster.config["lookback_hours"]), forecaster.horizon_hours)
    try:
        return forecaster.forecast(feeder_id, t, model_input), forecaster, t
    except MissingDataError as e:
        raise APIError(503, "insufficient_data", f"cannot forecast {feeder_id} at {t.isoformat()}: {e}") from None


@router.get("/summary", response_model=ForecastSummary, responses=ERRORS,
            summary="Tomorrow's peak and energy for all feeders", description="Roles: operator")
def forecast_summary(request: Request, user: User = Depends(require_roles("operator"))):
    forecaster, t = deps.forecaster(request), deps.as_of(request)
    items, unavailable = [], []
    for feeder_id in forecaster.feeder_ids:
        try:
            rows, _, _ = _forecast_rows(request, feeder_id)
        except APIError as e:
            if e.code != "insufficient_data":
                raise
            unavailable.append(Unavailable(feeder_id=feeder_id, reason=e.message))
            continue
        peak = rows.loc[rows["predicted_kw"].idxmax()]
        items.append(SummaryItem(feeder_id=feeder_id, peak_kw=round(float(peak["predicted_kw"]), 3),
                                 peak_ts=peak["target_ts"].to_pydatetime(),
                                 energy_kwh=round(float(rows["predicted_kw"].sum()), 3)))   # 24 one-hour values
    if not items:
        raise APIError(503, "insufficient_data", "no feeder has enough data for a forecast",
                       extra={"unavailable": [u.model_dump() for u in unavailable]})
    return ForecastSummary(items=items, model_version=forecaster.model_version, as_of=t.to_pydatetime(),
                           forecast_date_ist=t.tz_convert("Asia/Kolkata").date(), unavailable=unavailable)


@router.get("/{feeder_id}", response_model=Forecast, responses=ERRORS,
            summary="Hourly forecast", description="Roles: operator")
def forecast_feeder(request: Request, feeder_id: str,
                    horizon: int = Query(HORIZON_MAX, ge=1, le=HORIZON_MAX,
                                         description="hours ahead, 1-24 (default 24)"),
                    user: User = Depends(require_roles("operator"))):
    deps.known_feeder(request, feeder_id)
    rows, forecaster, t = _forecast_rows(request, feeder_id)
    points = [Point(target_ts=r.target_ts.to_pydatetime(), predicted_kw=round(float(r.predicted_kw), 3))
              for r in rows.head(horizon).itertuples()]
    return Forecast(feeder_id=feeder_id, model_version=forecaster.model_version, points=points,
                    as_of=t.to_pydatetime())


@router.get("/{feeder_id}/accuracy", response_model=Accuracy, responses=ERRORS,
            summary="Error metrics against actuals and baselines", description="Roles: operator, planner")
def forecast_accuracy(request: Request, feeder_id: str,
                      window: Literal["test", "rolling"] = Query(
                          "test", description="test = 1 Jul-29 Sep 2024; rolling = 6 rolling-origin cut-offs x 4 weeks"),
                      user: User = Depends(require_roles("operator", "planner"))):
    deps.known_feeder(request, feeder_id)
    acc = deps.accuracy(request)
    if window not in acc.results:
        raise APIError(503, "accuracy_unavailable", f"window '{window}' is not available: {acc.unavailable.get(window)}")
    s = acc.feeder(window, feeder_id)
    start, end = acc.periods[window]
    return Accuracy(
        feeder_id=feeder_id, window=window, wape=round(s["lstm"]["wape"], 4), rmse=round(s["lstm"]["rmse"], 4),
        baselines={k: Score(wape=round(v["wape"], 4), rmse=round(v["rmse"], 4)) for k, v in s["baselines"].items()},
        model_version=acc.model_version, period_start=start, period_end=end, hours=s["lstm"]["hours"],
        note=(f"Scored on days the model had not seen. The forecasts themselves come from "
              f"{deps.forecaster(request).model_version}, which has the same settings but was trained on all "
              f"data, so it cannot be scored; these are the scores of {acc.model_version}."))
