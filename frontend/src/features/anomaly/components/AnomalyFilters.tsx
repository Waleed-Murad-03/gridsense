interface Props {
  feeders: string[];
  feederId: string;
  onFeederChange: (value: string) => void;
  topKInput: string;
  onTopKChange: (value: string) => void;
  topKInvalid: boolean;
  sinceDate: string;
  onSinceDateChange: (value: string) => void;
}

export function AnomalyFilters({
  feeders,
  feederId,
  onFeederChange,
  topKInput,
  onTopKChange,
  topKInvalid,
  sinceDate,
  onSinceDateChange,
}: Props) {
  return (
    <div className="anomaly-filters">
      <label className="anomaly-field">
        <span>Feeder</span>
        <select
          aria-label="Feeder"
          value={feederId}
          onChange={(event) => onFeederChange(event.target.value)}
        >
          <option value="">All feeders</option>
          {feeders.map((feeder) => (
            <option key={feeder} value={feeder}>
              {feeder}
            </option>
          ))}
        </select>
      </label>

      <label className="anomaly-field anomaly-top-k">
        <span>Top K (inspection capacity)</span>
        <input
          aria-label="Top K (inspection capacity)"
          type="number"
          min={1}
          max={200}
          step={1}
          value={topKInput}
          aria-invalid={topKInvalid}
          aria-describedby="top-k-help"
          onChange={(event) => onTopKChange(event.target.value)}
        />
        <span id="top-k-help" className={topKInvalid ? "anomaly-field-error" : "anomaly-visually-hidden"}>
          Enter a whole number from 1 to 200.
        </span>
      </label>

      <label className="anomaly-field anomaly-since">
        <span>Scored since (IST)</span>
        <input
          aria-label="Scored since (IST)"
          type="date"
          value={sinceDate}
          aria-describedby="since-help"
          onChange={(event) => onSinceDateChange(event.target.value)}
        />
        <span id="since-help" className="anomaly-field-hint">
          Filters score runs generated on or after this IST date.
        </span>
      </label>
    </div>
  );
}
