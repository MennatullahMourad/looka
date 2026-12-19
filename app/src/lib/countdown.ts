// Pure helpers for the rest-alert timer (no React, no timers), so they are easy to test.
// The screen stores the START time and recomputes from the clock, instead of counting
// ticks down: a throttled tab or a phone that sleeps for a moment then shows the true time.

/** Whole seconds left, counted up (9.2 s left -> 10), clamped to 0..total. */
export function remainingSec(startMs: number, nowMs: number, totalSec: number): number {
  const left = totalSec - (nowMs - startMs) / 1000
  return Math.min(totalSec, Math.max(0, Math.ceil(left)))
}

/** Angle (degrees, 0..360) of the yellow part of the timer ring = the time that is left. */
export function ringDegrees(remaining: number, total: number): number {
  if (total <= 0) return 0
  const fraction = Math.min(1, Math.max(0, remaining / total))
  return Math.round(360 * fraction)
}

/** Seconds as a clock: 45 -> "0:45", 72 -> "1:12", 600 -> "10:00". Negative -> "0:00". */
export function formatClock(totalSec: number): string {
  const s = Math.max(0, Math.floor(totalSec))
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
}
