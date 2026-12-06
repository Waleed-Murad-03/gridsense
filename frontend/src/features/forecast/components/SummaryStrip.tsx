import type { ForecastSummary } from "../api/types";
import { formatIstDate, formatIstHour, istDateOf } from "../lib/time";

interface Props {
  summary: ForecastSummary;
  selected: string;
  onSelect: (feeder: string) => void;
}

/** Tomorrow's peak and energy for every feeder (from /api/v1/forecast/summary). */
export function SummaryStrip({ summary, selected, onSelect }: Props) {
  const day = summary.forecast_date_ist ?? (summary.items[0] ? istDateOf(summary.items[0].peak_ts) : null);
  const totalEnergy = summary.items.reduce((s, i) => s + i.energy_kwh, 0);
  const unavailable = summary.unavailable ?? [];
  return (
    <div>
      <p className="text-sm text-esy-text">
        {day ? <>Forecast for <strong className="text-esy-dark">{formatIstDate(day)}</strong> (India time)</> : "Tomorrow"}
        {" · "}{summary.items.length} feeders · total {Math.round(totalEnergy).toLocaleString("en-GB")} kWh{" "}
        <span className="chip ml-1">{summary.model_version}</span>
      </p>
      <div className="mt-3 overflow-x-auto">
        <table className="w-full min-w-[34rem] text-left text-sm">
          <caption className="sr-only">Forecast peak and energy per feeder; select a row to show that feeder</caption>
          <thead>
            <tr className="border-b border-esy-border text-esy-dark">
              <th scope="col" className="py-2 pr-3">Feeder</th>
              <th scope="col" className="py-2 pr-3 text-right">Peak (kW)</th>
              <th scope="col" className="py-2 pr-3">Peak hour (IST)</th>
              <th scope="col" className="py-2 text-right">Energy (kWh)</th>
            </tr>
          </thead>
          <tbody>
            {summary.items.map((i) => {
              const isSelected = i.feeder_id === selected;
              return (
                <tr key={i.feeder_id} className={`border-b border-esy-border/60 ${isSelected ? "bg-esy-green-pale" : ""}`}>
                  <th scope="row" className="py-1.5 pr-3 font-medium">
                    <button
                      type="button"
                      onClick={() => onSelect(i.feeder_id)}
                      aria-pressed={isSelected}
                      className={`rounded-md px-1.5 py-0.5 ${isSelected ? "font-bold text-esy-green-dark" : "text-esy-dark hover:text-esy-green-dark"}`}
                    >
                      {i.feeder_id}
                    </button>
                  </th>
                  <td className="py-1.5 pr-3 text-right tabular-nums">{i.peak_kw.toFixed(1)}</td>
                  <td className="py-1.5 pr-3 tabular-nums">{formatIstHour(i.peak_ts)}</td>
                  <td className="py-1.5 text-right tabular-nums">{Math.round(i.energy_kwh).toLocaleString("en-GB")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {unavailable.length > 0 && (
        <div role="status" className="mt-3 rounded-xl border border-amber-300 bg-amber-50 p-3 text-sm text-amber-900">
          <strong>No forecast for {unavailable.map((u) => u.feeder_id).join(", ")}.</strong> The service did not guess these:
          <ul className="mt-1 list-disc pl-5">
            {unavailable.map((u) => <li key={u.feeder_id}>{u.feeder_id}: {u.reason}</li>)}
          </ul>
        </div>
      )}
    </div>
  );
}
