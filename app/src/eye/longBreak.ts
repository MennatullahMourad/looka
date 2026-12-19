// 5-minute long break ("قفل 5 دقايق", architecture v2, Menna 2026-11-28): when it goes too far, one longer
// rest instead of more alerts. Same rules in Kotlin: android/.../eye/LongBreak.kt (keep both in step).
// Triggers (any one):
//   after_break   eyes still tired (battery < 25) within 10 min after a break ended
//   two_breaks    a 2nd break within 30 min
//   close_long    too close (reliable, < 30 cm) for 5 min in total within the last 15 min
//   stares        3 long stares within 10 min
//   continuous    90 min of use without 5 min away from the phone
// "3 ignored full screens" needs no rule of its own: an ignored full screen already becomes a break
// (AlertPolicy complyMs), and a 2nd break within 30 min is the long break. (dark + close comes with T6.) Max 2 a day; none in the 30 min after one. No PIN to end it early (Menna 2026-11-29).
// It replaces any open alert, also the 2-minute break that triggered it. Numbers are first choices, to be tuned on the T0 logs.
import type { EyeState } from './types.ts'

export type LongBreakReason = 'after_break' | 'two_breaks' | 'close_long' | 'stares' | 'continuous'

export const LONG_BREAK = {
  seconds: 300,
  maxPerDay: 2,
  quietAfterMs: 30 * 60_000,
  afterBreakMs: 10 * 60_000,
  tiredLevel: 25,
  twoBreaksMs: 30 * 60_000,
  closeCm: 30,
  closeSec: 300,
  closeWindowMs: 15 * 60_000,
  staresCount: 3,
  staresWindowMs: 10 * 60_000,
  continuousMs: 90 * 60_000,
  awayResetMs: 5 * 60_000,
} as const

export class LongBreak {
  private breaks: number[] = []
  private stares: number[] = []
  private closeSecs: number[] = [] // one entry per too-close second
  private lastBreakEnd: number | null = null
  private breakEndsAt: number | null = null
  private useStart: number | null = null
  private awaySince: number | null = null
  private lastLong: number | null = null
  private day = ''
  private today = 0
  private until: number | null = null

  /** "day,count" so the daily limit survives a restart. */
  stored(): string {
    return `${this.day},${this.today}`
  }

  restore(s: string | null) {
    const [d, c] = (s ?? '').split(',')
    if (d && Number.isFinite(Number(c))) {
      this.day = d
      this.today = Number(c)
    }
  }

  /** Why the running long break started. */
  reason: LongBreakReason | null = null

  active(now: number): boolean {
    return this.until !== null && now < this.until
  }

  secondsLeft(now: number): number {
    return this.until === null ? 0 : Math.max(0, Math.ceil((this.until - now) / 1000))
  }

  /** Raw events (only long_stare is used here). */
  onEvent(type: string, now: number) {
    if (type === 'long_stare') this.stares.push(now)
  }

  /** What the alert policy showed (only breaks are used here). */
  onNudge(action: string, now: number, breakSeconds = 120) {
    if (action === 'break') {
      this.breaks.push(now)
      this.breakEndsAt = now + breakSeconds * 1000
    }
  }

  /**
   * Once a second. `day` = local date (YYYY-MM-DD), `battery` = eye battery 0-100 (null if unknown).
   * Returns the reason when the long break starts now, else null.
   */
  onSecond(s: Pick<EyeState, 'reliable' | 'reason' | 'distanceCm'>, battery: number | null, now: number, day: string): LongBreakReason | null {
    if (day !== this.day) {
      this.day = day
      this.today = 0
    }
    if (this.breakEndsAt !== null && now >= this.breakEndsAt) {
      this.lastBreakEnd = this.breakEndsAt
      this.breakEndsAt = null
    }
    // continuous use: reset after 5 min away
    if (s.reason === 'no_face') {
      if (this.awaySince === null) this.awaySince = now
      if (now - this.awaySince >= LONG_BREAK.awayResetMs) this.useStart = null
    } else {
      this.awaySince = null
      if (this.useStart === null) this.useStart = now
    }
    if (s.reliable && s.distanceCm !== null && s.distanceCm < LONG_BREAK.closeCm) this.closeSecs.push(now)
    this.prune(now)

    if (this.active(now)) return null
    if (this.until !== null) {
      this.until = null // just ended: a fresh start
      this.useStart = s.reason === 'no_face' ? null : now
    }
    if (this.today >= LONG_BREAK.maxPerDay) return null
    if (this.lastLong !== null && now - this.lastLong < LONG_BREAK.quietAfterMs) return null
    const reason = this.check(battery, now)
    // while a 2-minute break runs only the triggers made by that very break count (it is replaced)
    if (reason === null || (this.breakEndsAt !== null && reason !== 'two_breaks')) return null
    this.start(now)
    this.reason = reason
    return reason
  }

  private check(battery: number | null, now: number): LongBreakReason | null {
    if (this.lastBreakEnd !== null && now - this.lastBreakEnd <= LONG_BREAK.afterBreakMs && battery !== null && battery < LONG_BREAK.tiredLevel)
      return 'after_break'
    if (this.breaks.length >= 2) return 'two_breaks'
    if (this.closeSecs.length >= LONG_BREAK.closeSec) return 'close_long'
    if (this.stares.length >= LONG_BREAK.staresCount) return 'stares'
    if (this.useStart !== null && now - this.useStart >= LONG_BREAK.continuousMs) return 'continuous'
    return null
  }

  private start(now: number) {
    this.until = now + LONG_BREAK.seconds * 1000
    this.lastLong = now
    this.today += 1
    this.breaks = []
    this.stares = []
    this.closeSecs = []
    this.lastBreakEnd = null
    this.breakEndsAt = null
  }

  private prune(now: number) {
    this.breaks = this.breaks.filter((t) => now - t < LONG_BREAK.twoBreaksMs)
    this.stares = this.stares.filter((t) => now - t < LONG_BREAK.staresWindowMs)
    while (this.closeSecs.length > 0 && now - this.closeSecs[0]! >= LONG_BREAK.closeWindowMs) this.closeSecs.shift()
  }
}
