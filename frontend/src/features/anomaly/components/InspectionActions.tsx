import { useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { useQueryClient } from "@tanstack/react-query";

import { anomalyKeys, useSubmitFeedback } from "../api/hooks";
import type {
  FeedbackRequest,
  FeedbackResponse,
  InspectionOutcome,
} from "../types";
import { ApiErrorState } from "./ApiState";
import { todayInKolkata } from "./inspectionDate";

const OPTIONS: { outcome: InspectionOutcome; label: string }[] = [
  { outcome: "confirmed", label: "Confirm anomaly" },
  { outcome: "false_positive", label: "False positive" },
];

export function InspectionActions({
  meterId,
  onRecorded,
}: {
  meterId: string;
  onRecorded: (
    outcome: InspectionOutcome,
    result: FeedbackResponse,
  ) => void;
}) {
  const [selectedOutcome, setSelectedOutcome] =
    useState<InspectionOutcome | null>(null);
  const [inspector, setInspector] = useState("");
  const [inspectedOn, setInspectedOn] = useState(todayInKolkata);
  const [notes, setNotes] = useState("");
  const [submissionError, setSubmissionError] = useState<unknown>(null);
  const [receipt, setReceipt] = useState<{
    outcome: InspectionOutcome;
    response: FeedbackResponse;
  } | null>(null);
  const mutation = useSubmitFeedback();
  const queryClient = useQueryClient();
  const dialogTrigger = useRef<HTMLButtonElement>(null);

  function closeDialog() {
    setSelectedOutcome(null);
    requestAnimationFrame(() => dialogTrigger.current?.focus());
  }

  function handleDialogKeys(event: KeyboardEvent<HTMLElement>) {
    if (event.key === "Escape" && !mutation.isPending) {
      event.preventDefault();
      closeDialog();
    }
    if (event.key !== "Tab") return;
    const controls = event.currentTarget.querySelectorAll<HTMLElement>(
      "input:not(:disabled), textarea:not(:disabled), button:not(:disabled)",
    );
    const first = controls[0];
    const last = controls[controls.length - 1];
    if (event.shiftKey && event.target === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && event.target === last) {
      event.preventDefault();
      first.focus();
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedOutcome) return;
    setSubmissionError(null);
    const feedback: FeedbackRequest = {
      outcome: selectedOutcome,
      inspector: inspector.trim(),
      inspected_on: inspectedOn,
      ...(notes.trim() ? { notes: notes.trim() } : {}),
    };
    try {
      const result = await mutation.mutateAsync({ meterId, feedback });
      onRecorded(selectedOutcome, result);
      setReceipt({ outcome: selectedOutcome, response: result });
      await queryClient.invalidateQueries({ queryKey: anomalyKeys.lists() });
      closeDialog();
      setNotes("");
    } catch (error) {
      setSubmissionError(error);
    }
  }

  return (
    <section className="anomaly-actions" aria-label="Inspection feedback">
      <h3>Inspection outcome</h3>
      <p className="anomaly-detail-hint">
        Feedback is saved for this meter and inspection date. It does not trigger retraining.
      </p>
      <div className="anomaly-action-buttons">
        {OPTIONS.map(({ outcome, label }) => (
          <button
            key={outcome}
            className={
              outcome === "confirmed"
                ? "anomaly-button anomaly-button-primary"
                : "anomaly-button anomaly-button-secondary"
            }
            type="button"
            disabled={mutation.isPending}
            onClick={(event) => {
              dialogTrigger.current = event.currentTarget;
              setSubmissionError(null);
              setSelectedOutcome(outcome);
            }}
          >
            {label}
          </button>
        ))}
      </div>

      {receipt && (
        <div className="anomaly-success" role="status">
          <strong>
            {receipt.response.created === false
              ? "Inspection already recorded."
              : "Feedback saved."}
          </strong>
          <span>
            {" "}Label ID: {receipt.response.label_id ?? receipt.response.inspection_id}
          </span>
          {(receipt.outcome === "access_denied" ||
            receipt.response.used_for_training === false) && (
            <span> This outcome is not used as a supervised training label.</span>
          )}
        </div>
      )}

      {selectedOutcome && (
        <div className="anomaly-dialog-backdrop">
          <section
            className="anomaly-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="feedback-dialog-title"
            onKeyDown={handleDialogKeys}
          >
            <h3 id="feedback-dialog-title">
              Confirm {OPTIONS.find((option) => option.outcome === selectedOutcome)?.label.toLowerCase()}
            </h3>
            <p>
              Record this outcome for <strong>{meterId}</strong>. You can safely
              retry an identical submission for the same inspector and date.
            </p>
            {selectedOutcome === "access_denied" && (
              <div className="anomaly-degraded">
                Access denied means the inspector could not reach the meter.
                This outcome is retained as feedback but is not used as a
                supervised training label.
              </div>
            )}
            {submissionError !== null && (
              <ApiErrorState error={submissionError} label="inspection feedback" />
            )}
            <form className="anomaly-feedback-form" onSubmit={(event) => void submit(event)}>
              <label className="anomaly-field">
                <span>Inspector</span>
                <input
                  autoFocus
                  required
                  maxLength={120}
                  value={inspector}
                  onChange={(event) => setInspector(event.target.value)}
                />
              </label>
              <label className="anomaly-field">
                <span>Inspected on</span>
                <input
                  required
                  type="date"
                  value={inspectedOn}
                  onChange={(event) => setInspectedOn(event.target.value)}
                />
              </label>
              <label className="anomaly-field">
                <span>Note (optional)</span>
                <textarea
                  maxLength={1000}
                  rows={3}
                  value={notes}
                  onChange={(event) => setNotes(event.target.value)}
                />
              </label>
              <div className="anomaly-dialog-actions">
                <button
                  className="anomaly-button anomaly-button-secondary"
                  type="button"
                  disabled={mutation.isPending}
                  onClick={closeDialog}
                >
                  Cancel
                </button>
                <button
                  className="anomaly-button anomaly-button-primary"
                  type="submit"
                  disabled={mutation.isPending || !inspector.trim() || !inspectedOn}
                >
                  {mutation.isPending ? "Saving…" : "Confirm and save"}
                </button>
              </div>
            </form>
          </section>
        </div>
      )}
    </section>
  );
}
