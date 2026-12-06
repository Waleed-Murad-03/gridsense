// The 12 feeders (docs/data-rules.md: IDs are F01 to F12).
export const FEEDERS = Array.from({ length: 12 }, (_, i) => `F${String(i + 1).padStart(2, "0")}`);
export const DEFAULT_FEEDER = "F01";

export function isFeeder(value: string | null): value is string {
  return value !== null && FEEDERS.includes(value);
}
