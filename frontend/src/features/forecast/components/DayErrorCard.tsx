import type { DayError } from "../lib/dayError";

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** How far off the forecast was on this one day (not the model's overall accuracy). */
export function DayErrorCard({ error, modelVersion }: { error: DayError; modelVersion: string }) {
  const { hours, excludedMissing, excludedOutage, wape, biggestMiss } = error;
  const excluded = [
    excludedMissing > 0 && `${plural(excludedMissing, "missing hour")}`,
    excludedOutage > 0 && `${plural(excludedOutage, "outage hour")}`,
  ].filter(Boolean);
  return (
    <section aria-labelledby="day-error-title" className="rounded-xl border border-esy-border bg-esy-background p-4">
      <h3 id="day-error-title" className="text-base font-semibold text-esy-dark">
        How far off was this forecast? <span className="font-normal text-esy-text">(this day only)</span>{" "}
        <span className="chip ml-1">{modelVersion}</span>
      </h3>
      {hours === 0 || wape === null ? (
        <p className="mt-2 text-sm text-esy-text">No hours can be compared yet: there is no measured load outside outages.</p>
      ) : (
        <dl className="mt-3 grid gap-4 sm:grid-cols-3">
          <div>
            <dt className="text-sm text-esy-text">Error for the day (WAPE)</dt>
            <dd className="text-2xl font-bold text-esy-dark tabular-nums">{wape.toFixed(1)} %</dd>
          </div>
          {biggestMiss && (
            <div>
              <dt className="text-sm text-esy-text">Biggest hourly miss</dt>
              <dd className="text-2xl font-bold text-esy-dark tabular-nums">{Math.abs(biggestMiss.diff_kw).toFixed(1)} kW</dd>
              <dd className="text-xs text-esy-text">
                at {biggestMiss.hour} IST: forecast {biggestMiss.forecast_kw.toFixed(1)} kW, actual {biggestMiss.actual_kw.toFixed(1)} kW
                ({biggestMiss.diff_kw > 0 ? "too high" : biggestMiss.diff_kw < 0 ? "too low" : "exact"})
              </dd>
            </div>
          )}
          <div>
            <dt className="text-sm text-esy-text">Hours counted</dt>
            <dd className="text-2xl font-bold text-esy-dark tabular-nums">{hours}</dd>
            <dd className="text-xs text-esy-text">{excluded.length > 0 ? `left out: ${excluded.join(", ")}` : "none left out"}</dd>
          </div>
        </dl>
      )}
      <p className="mt-3 text-xs text-esy-text">
        This is one day, so it is not the model's overall accuracy; see "How accurate is it?" below for scores over many unseen
        days. Only hours with a measured value are counted, and outage hours are left out because their load is not normal demand.
      </p>
    </section>
  );
}
