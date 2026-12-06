// Types for the forecast API, written from contracts/api/forecast.yaml.
// Fields in the contract are required here; fields our service adds on top
// (allowed: additive changes) are optional and marked "additive".
// types.contract.test.ts checks these against the YAML file.

export type FeederId = string;
export type AccuracyWindow = "test" | "rolling";

/** contract: components.schemas.Point */
export interface Point {
  target_ts: string; // ISO 8601, UTC: start of the forecast hour
  predicted_kw: number;
}

/** contract: components.schemas.Forecast */
export interface Forecast {
  feeder_id: FeederId;
  model_version: string;
  points: Point[];
  as_of?: string; // additive: forecast time (UTC)
}

/** contract: ForecastSummary.items[] */
export interface SummaryItem {
  feeder_id: FeederId;
  peak_kw: number;
  peak_ts: string; // UTC
  energy_kwh: number;
}

/** contract: components.schemas.ForecastSummary */
export interface ForecastSummary {
  items: SummaryItem[];
  model_version: string;
  as_of?: string; // additive
  forecast_date_ist?: string; // additive: YYYY-MM-DD, India time
  unavailable?: { feeder_id: FeederId; reason: string }[]; // additive: feeders with no forecast
}

export interface Score {
  wape: number; // percent
  rmse: number; // kW
}

/** contract: components.schemas.Accuracy */
export interface Accuracy {
  feeder_id: FeederId;
  window: string;
  wape: number; // percent
  rmse: number; // kW
  baselines: Record<string, Score>; // contract: "object"
  model_version: string;
  period_start?: string; // additive
  period_end?: string; // additive
  hours?: number; // additive
  note?: string; // additive
}

/** contract: components.schemas.ActualPoint (route /api/v1/forecast/{feeder_id}/actuals) */
export interface ActualPoint {
  target_ts: string; // ISO 8601, UTC: start of the hour
  actual_kw: number | null; // measured kW; null = missing hour (never zero-filled)
  is_outage: boolean | null; // true inside an outage (low load is real); null = no row for this hour
  is_estimated: boolean | null; // true when the cleaned value was estimated; null = no row
}

/** contract: components.schemas.Actuals */
export interface Actuals {
  feeder_id: FeederId;
  as_of: string; // UTC: the same first hour as the forecast
  points: ActualPoint[];
  note: string; // where the measured load comes from
}

/** contract: components.schemas.Error */
export interface ApiErrorBody {
  code: string;
  message: string;
  request_id: string;
  checks?: Record<string, string>; // additive, on 503 from /ready
}
