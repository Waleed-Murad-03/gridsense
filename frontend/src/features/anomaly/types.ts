export type InspectionOutcome =
  | "confirmed"
  | "false_positive"
  | "no_issue"
  | "access_denied";

export interface AnomalyItem {
  meter_id: string;
  feeder_id?: string | null;
  category?: string | null;
  score?: number | null;
  rank?: number | null;
  reasons?: string[] | null;
  model_version?: string | null;
  run_id?: string | null;
  scored_at?: string | null;
}

export interface AnomalyList {
  items: AnomalyItem[];
  model_version?: string | null;
}

export interface DailyHistoryPoint {
  day: string;
  kwh_mean: number | null;
  peer_p10?: number | null;
  peer_median?: number | null;
  peer_p90?: number | null;
}

export interface AnomalyDetail {
  meter_id: string;
  feeder_id?: string | null;
  category?: string | null;
  sanctioned_kw?: number | null;
  score?: number | null;
  rank?: number | null;
  reasons?: string[] | null;
  features?: Record<string, number | boolean | null> | null;
  history_daily?: DailyHistoryPoint[] | null;
  history_kwh?: number[] | null;
  peer_band_kwh?: number[] | null;
}

export interface MeterHistoryDay {
  day: string;
  consumption_kwh: number | null;
  peer_lower_kwh: number | null;
  peer_upper_kwh: number | null;
  peer_count: number;
}

export interface MeterHistory {
  meter_id: string;
  days: MeterHistoryDay[];
}

export interface FeedbackRequest {
  outcome: InspectionOutcome;
  inspector: string;
  inspected_on: string;
  notes?: string;
}

export interface FeedbackResponse {
  inspection_id: string;
  label_id?: string;
  status: string;
  created?: boolean;
  used_for_training?: boolean;
}

export interface ModelInfo {
  service: string;
  version: string;
  model_version: string;
  stub: boolean;
}
