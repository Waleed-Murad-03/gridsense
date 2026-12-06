import type { AccuracyWindow } from "../api/types";

export function isAccuracyWindow(v: string | null): v is AccuracyWindow {
  return v === "test" || v === "rolling";
}

export const WINDOW_LABELS: Record<AccuracyWindow, string> = {
  test: "Test period (Jul–Sep 2024)",
  rolling: "Rolling origin (6 cut-offs)",
};
