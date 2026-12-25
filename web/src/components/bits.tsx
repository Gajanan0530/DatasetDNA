// Small shared pieces: the confidence meter, the low-confidence badge, error and
// loading notes.

import type { ReactNode } from "react";

import { ApiError } from "../api";
import { LOW_CONFIDENCE, isLow, pct } from "../logic";

export function WarnIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <path d="M8 1.5 15 14H1L8 1.5Z" fill="currentColor" />
      <path d="M8 6v4" stroke="#0b0b0b" strokeWidth="1.6" strokeLinecap="round" />
      <circle cx="8" cy="12" r="0.9" fill="#0b0b0b" />
    </svg>
  );
}

export function LowBadge({ confidence }: { confidence: number | null | undefined }) {
  if (!isLow(confidence)) return null;
  return (
    <span className="badge low" data-testid="low-badge" title={`Below ${pct(LOW_CONFIDENCE)}: treat this link as a lead, not a finding`}>
      <WarnIcon /> Low confidence
    </span>
  );
}

/** A single-value meter (a stat, not a chart): the value as text, the bar as support. */
export function ConfidenceMeter({ value, label, lowState = true }: { value: number; label: string; lowState?: boolean }) {
  const low = lowState && isLow(value);
  return (
    <div className={`meter${low ? " low" : ""}`} data-testid="confidence">
      <div
        className="track"
        role="meter"
        aria-label={label}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(value * 100)}
        aria-valuetext={`${pct(value)}${low ? ", low confidence" : ""}`}
      >
        <div className="fill" style={{ width: `${Math.max(2, value * 100)}%` }} />
      </div>
      <span className="value">{pct(value)}</span>
    </div>
  );
}

export function ErrorNote({ error, children }: { error: unknown; children?: ReactNode }) {
  const msg = error instanceof ApiError ? error.message : "Something went wrong.";
  return (
    <div className="error" role="alert">
      <strong>Could not load this.</strong> {msg} {children}
    </div>
  );
}

export function Loading({ what }: { what: string }) {
  return (
    <p className="muted" role="status" aria-live="polite">
      Loading {what}…
    </p>
  );
}
