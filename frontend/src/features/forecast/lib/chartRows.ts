import type { Point } from "../api/types";
import { formatIstHour } from "./time";

export interface ChartRow {
  hour: string;
  ts: string;
  forecast_kw: number;
}

export function toChartRows(points: Point[]): ChartRow[] {
  return points.map((p) => ({ hour: formatIstHour(p.target_ts), ts: p.target_ts, forecast_kw: p.predicted_kw }));
}
