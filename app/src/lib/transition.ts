// Transition assistant rules (docs/IDEA.md Part 3), as pure functions so they are easy to test.
// Parents set a study time and a sleep time (HH:mm, local). Before each one:
//   warn  : from `warnMin` until `dimMin` minutes before -> gentle reminder, the child may finish
//   dim   : the last `dimMin` minutes -> the screen darkens gradually (0 -> maxDim)
//   due   : at the time -> lock (PIN + 2-minute eye break) until the parent unlocks
// High visual load -> the reminder starts earlier (`highLoadWarnMin`).
// All the numbers in DEFAULT_TRANSITION are MOCK values for the demo, except 30 / 5 minutes,
// which come from IDEA.md; none of them is in CONTRACT v0.1.

export type TransitionKind = 'study' | 'sleep'
export type Schedule = { studyAt: string; sleepAt: string } // HH:mm, local time

export type TransitionConfig = {
  warnMin: number // reminder starts this many minutes before
  highLoadWarnMin: number // ...or this many when the visual load is high
  dimMin: number // dimming starts this many minutes before
  minDim: number // first dim level, visible from the start (Menna 2026-11-28: the dimming was not noticed)
  maxDim: number // darkest dim level (0..1) just before the lock
  lockHoldMin: number // how long after the time the lock still applies if it was missed
}

export const DEFAULT_TRANSITION: TransitionConfig = {
  warnMin: 30, // IDEA.md
  highLoadWarnMin: 45, // mock
  dimMin: 10, // architecture v2 (2026-11-28): the last 10 minutes (was 5, IDEA.md)
  minDim: 0.15,
  maxDim: 0.6, // mock
  lockHoldMin: 60, // mock
}

export type TransitionPhase =
  | { phase: 'idle' }
  | { phase: 'warn'; kind: TransitionKind; at: number; msLeft: number }
  | { phase: 'dim'; kind: TransitionKind; at: number; msLeft: number; level: number }
  | { phase: 'due'; kind: TransitionKind; at: number }

const MIN = 60_000

/** "19:30" -> minutes after midnight; null if the text is not a valid HH:mm. */
export function parseHHmm(text: string): number | null {
  const m = /^([01]?\d|2[0-3]):([0-5]\d)$/.exec(text.trim())
  return m ? Number(m[1]) * 60 + Number(m[2]) : null
}

/** "19:30" -> "7:30 م" (12-hour time with the Arabic ص / م, how the pages show times). */
export function formatHHmm12(text: string): string {
  const minutes = parseHHmm(text)
  if (minutes === null) return text
  const h = Math.floor(minutes / 60)
  const m = minutes % 60
  return `${h % 12 === 0 ? 12 : h % 12}:${String(m).padStart(2, '0')} ${h < 12 ? 'ص' : 'م'}`
}

/** The local times (ms) of `hhmm` yesterday, today and tomorrow, around `nowMs`. */
function occurrences(nowMs: number, hhmm: string): number[] {
  const minutes = parseHHmm(hhmm)
  if (minutes === null) return []
  const day = new Date(nowMs)
  return [-1, 0, 1].map((offset) => {
    const d = new Date(day.getFullYear(), day.getMonth(), day.getDate() + offset)
    d.setMinutes(minutes) // setMinutes handles minutes > 59 and DST like a wall clock
    return d.getTime()
  })
}

/**
 * Where we are in the transition at `nowMs`.
 * `handled`: times (ms) of transitions the parent already unlocked; they are skipped.
 * If several transitions are close, the most urgent one wins (due > dim > warn, then earliest).
 */
export function transitionPhase(
  nowMs: number,
  schedule: Schedule,
  options: { config?: TransitionConfig; highLoad?: boolean; handled?: ReadonlySet<number> } = {},
): TransitionPhase {
  const cfg = options.config ?? DEFAULT_TRANSITION
  const handled = options.handled ?? new Set<number>()
  const warnMs = (options.highLoad ? cfg.highLoadWarnMin : cfg.warnMin) * MIN
  const dimMs = cfg.dimMin * MIN
  const rank = { due: 0, dim: 1, warn: 2 } as const

  let best: Exclude<TransitionPhase, { phase: 'idle' }> | null = null
  const kinds: [TransitionKind, string][] = [
    ['study', schedule.studyAt],
    ['sleep', schedule.sleepAt],
  ]
  for (const [kind, hhmm] of kinds) {
    for (const at of occurrences(nowMs, hhmm)) {
      if (handled.has(at)) continue
      const msLeft = at - nowMs
      let candidate: Exclude<TransitionPhase, { phase: 'idle' }> | null = null
      if (msLeft <= 0 && -msLeft < cfg.lockHoldMin * MIN) {
        candidate = { phase: 'due', kind, at }
      } else if (msLeft > 0 && msLeft <= dimMs) {
        const level = cfg.minDim + (cfg.maxDim - cfg.minDim) * (1 - msLeft / dimMs)
        candidate = { phase: 'dim', kind, at, msLeft, level: Math.round(level * 100) / 100 }
      } else if (msLeft > dimMs && msLeft <= warnMs) {
        candidate = { phase: 'warn', kind, at, msLeft }
      }
      if (
        candidate &&
        (best === null ||
          rank[candidate.phase] < rank[best.phase] ||
          (rank[candidate.phase] === rank[best.phase] && candidate.at < best.at))
      ) {
        best = candidate
      }
    }
  }
  return best ?? { phase: 'idle' }
}

/** Whole minutes left, counted up (4 min 10 s -> 5), for "فاضل 5 دقايق". */
export function minutesLeft(msLeft: number): number {
  return Math.max(0, Math.ceil(msLeft / MIN))
}

/**
 * Spoken reminders before a transition (Menna 2026-11-23): at 30, 15, 10 and 5 minutes before
 * (5 = when the dimming starts), each said once. Returns the stage that is due now: the smallest
 * stage that `msLeft` is already inside (12 min left -> 15), or null when more than 30 min are left.
 */
export function reminderStage(msLeft: number): 30 | 15 | 10 | 5 | null {
  if (msLeft <= 0) return null
  const stages = [5, 10, 15, 30] as const
  return stages.find((s) => msLeft <= s * MIN) ?? null
}
