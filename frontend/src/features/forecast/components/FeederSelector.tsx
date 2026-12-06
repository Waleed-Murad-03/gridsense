import { useId } from "react";

import { FEEDERS } from "../lib/feeders";

interface Props {
  value: string;
  onChange: (feeder: string) => void;
}

/** A native <select>: keyboard-usable (arrows, type-ahead) and labelled for screen readers. */
export function FeederSelector({ value, onChange }: Props) {
  const id = useId();
  return (
    <div className="flex flex-col gap-1">
      <label htmlFor={id} className="text-sm font-semibold text-esy-dark">
        Feeder
      </label>
      <select
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="min-w-36 rounded-xl border border-esy-border bg-white px-3 py-2 text-sm font-medium text-esy-dark shadow-card hover:border-esy-green/40"
      >
        {FEEDERS.map((f) => (
          <option key={f} value={f}>
            {f}
          </option>
        ))}
      </select>
    </div>
  );
}
