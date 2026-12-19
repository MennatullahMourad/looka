// Looka's eye battery (architecture v2, Menna 2026-11-28). Same rules in Kotlin: EyeBattery.kt.
// A picture of eye load the child can understand: it empties while the child looks at the screen
// (faster when too close, blinking much less than their own baseline, or in the dark) and fills
// again during rest screens and while the child is away from the phone.
// Not medical: a simple, explainable rule set. Menna 2026-11-28: normal use empties it in 90 minutes (the
// same 90 min as the v2 lock trigger "90 min continuous"); every alert takes a bit more; a 2-minute break
// gives back half.
import type { EyeState } from './types.ts'

export const BATTERY = {
  full: 100,
  drainMin: 90, // minutes of normal use from full to empty
  alertCost: 5, // each alert shown (hint / full screen / rest) takes this much
  closeCm: 30, // closer than this: drain x2
  veryCloseCm: 20, // closer than this: drain x3
  lowBlinkRatio: 0.6, // blink rate below 60 % of the child's baseline: +50 %
  darkExtra: 0.3, // dark room: +30 %
  restFullMin: 4, // during a rest / break screen: empty -> full in 4 min (2-min break = +50)
  awayFullMin: 10, // away from the phone (no face, or phone not in use): empty -> full in 10 min
  gapSec: 5, // more than this between two seconds = the phone was not watching (screen off): count as away
}

export type BatteryMood = 'good' | 'ok' | 'tired' | 'empty'

/** good >= 50, ok >= 25, tired >= 10, else empty. */
export function batteryMood(level: number): BatteryMood {
  if (level >= 50) return 'good'
  if (level >= 25) return 'ok'
  if (level >= 10) return 'tired'
  return 'empty'
}

/** How many times faster than normal the battery empties this second (0 = not using the screen). */
export function drainFactor(s: Pick<EyeState, 'reliable' | 'reason' | 'distanceCm' | 'blinkRatePerMin' | 'blinkBaselinePerMin' | 'lighting'>): number {
  if (s.reason === 'no_face') return 0
  if (!s.reliable) return s.lighting === 'dark' ? 1 + BATTERY.darkExtra : 1 // using it, but no numbers to judge
  let f = 1
  const d = s.distanceCm
  if (d !== null) {
    if (d < BATTERY.veryCloseCm) f += 2
    else if (d < BATTERY.closeCm) f += 1
  }
  const rate = s.blinkRatePerMin
  const base = s.blinkBaselinePerMin
  if (rate !== null && base !== null && base > 0 && rate < BATTERY.lowBlinkRatio * base) f += 0.5
  if (s.lighting === 'dark') f += BATTERY.darkExtra
  return f
}

export class EyeBattery {
  level: number
  private lastMs: number | null
  private restUntilMs = 0

  constructor(level: number = BATTERY.full, lastMs: number | null = null) {
    this.level = Math.min(BATTERY.full, Math.max(0, level))
    this.lastMs = lastMs
  }

  /** A rest or break screen started: the next `seconds` count as rest. */
  startRest(seconds: number, nowMs: number) {
    this.restUntilMs = Math.max(this.restUntilMs, nowMs + seconds * 1000)
  }

  /** An alert was shown to the child (nudge hint / full / rest). */
  onAlert() {
    this.level = Math.max(0, this.level - BATTERY.alertCost)
  }

  /** Time with no ticks at all (screen off, app closed): counts as away. */
  private away(sec: number) {
    this.level += (sec * BATTERY.full) / (BATTERY.awayFullMin * 60)
  }

  /** Call once a second with the latest state; returns the rounded level. */
  onSecond(s: Parameters<typeof drainFactor>[0], nowMs: number): number {
    const gap = this.lastMs === null ? 1 : (nowMs - this.lastMs) / 1000
    this.lastMs = nowMs
    if (gap > BATTERY.gapSec) this.away(gap - 1)
    const f = drainFactor(s)
    if (nowMs < this.restUntilMs) this.level += BATTERY.full / (BATTERY.restFullMin * 60)
    else if (f === 0) this.away(1)
    else this.level -= (f * BATTERY.full) / (BATTERY.drainMin * 60)
    this.level = Math.min(BATTERY.full, Math.max(0, this.level))
    return Math.round(this.level)
  }

  /** "level,lastMs" for storage. */
  stored(): string {
    return `${this.level.toFixed(2)},${this.lastMs ?? 0}`
  }

  static parse(s: string | null): EyeBattery {
    const [a, b] = (s ?? '').split(',').map(Number)
    if (a === undefined || !Number.isFinite(a) || b === undefined || !Number.isFinite(b) || b <= 0) return new EyeBattery()
    return new EyeBattery(a, b)
  }
}
