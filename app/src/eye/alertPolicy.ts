// Alert policy (T5, Menna 2026-11-28): turns the decision engine's raw events into what the child sees.
// The engine says WHAT was measured (too_close, back_ok, low_blink, long_stare, eyes_tired); this layer
// decides HOW MUCH to interrupt. Same rules in Kotlin: android/.../eye/AlertPolicy.kt (keep both in step).
//
// Principles (decided 2026-11-28):
//  1. too_close escalates (hint -> full -> break). The blink signals keep their own alerts as before
//     (Menna 2026-11-28): low_blink = small banner, long_stare / eyes_tired = full-screen rest; they become
//     part of the per-child eye load in v2 (PROJECT.md). Nothing escalates while the face is not reliably seen.
//  3. Comply and release: a full-screen too_close alert closes as soon as the child moves back, with praise.
//     No stars for alerts (decision 2026-11-03: a child could move close on purpose to earn them).
//  4. Interruption budget: 5 too_close alerts in 10 min, or a 5th full screen within an hour, or 10 s of
//     ignoring a full screen -> one 2-minute break with an off-screen activity, instead of more alerts.
//  Calm reset: 10 min without a too_close -> back to the gentle hint.
// The numbers are first choices, to be tuned on the T0 logs.
import type { LongBreakReason } from './longBreak.ts'
import type { EyeEvent, EyeEventType } from './types.ts'

export type NudgeSignal = 'too_close' | 'low_blink' | 'long_stare' | 'eyes_tired'
export type Nudge =
  | { action: 'hint'; signal: NudgeSignal } // small banner + voice, the screen stays usable
  | { action: 'full'; signal: 'too_close' } // full screen until the child moves back
  | { action: 'close'; signal: 'too_close'; praise: boolean } // the child moved back (praise) or left the camera
  | { action: 'break'; activity: number; seconds: number } // 2-minute break, one off-screen activity
  | { action: 'rest'; signal: 'long_stare' | 'eyes_tired' } // the full-screen rest alert, as before T5
  | { action: 'longBreak'; reason: LongBreakReason | null; seconds: number } // v2 5-minute long break (longBreak.ts); seconds = left

export const POLICY = {
  hintToFullMs: 5_000, // still too close 5 s after the hint's line ends (hintLineEnded; else after the hint) -> full screen
  hintMaxMs: 15_000, // hard cap: full screen at most 15 s after the hint, even if the line never ends (= corner max)
  complyMs: 10_000, // full screen ignored for 10 s -> break
  strikeWindowMs: 10 * 60_000,
  strikesForBreak: 5, // too_close alerts in the window
  fullWindowMs: 60 * 60_000,
  maxFullPerHour: 4, // the 5th full screen within an hour becomes a break
  calmResetMs: 10 * 60_000,
  breakSeconds: 120,
  leftCameraMs: 3_000, // full screen open and the face not seen for 3 s -> the child left: close, no praise
} as const

export const BREAK_ACTIVITY_COUNT = 5

const SOFT: readonly EyeEventType[] = ['low_blink', 'long_stare', 'eyes_tired']

export class AlertPolicy {
  private level = 0 // 0 = next too_close is a hint, 1 = hint given, 2 = full screens
  private strikes: number[] = []
  private fulls: number[] = []
  private lastStrikeAt: number | null = null
  private close = false // too close right now (between too_close and back_ok)
  private hintAt: number | null = null // hint given, waiting for the child to move back
  private linePlaying = false // the hint's line is being spoken: the 5 s wait for its end
  private hintCapAt = 0 // full screen at the latest (only read while hintAt is set)
  private fullSince: number | null = null // full screen open since
  private breakUntil: number | null = null
  private breaks = 0
  private lastTick: number | null = null
  private unreliableFor = 0

  private readonly cfg: typeof POLICY

  constructor(cfg: typeof POLICY = POLICY) {
    this.cfg = cfg
  }

  inBreak(now: number): boolean {
    return this.breakUntil !== null && now < this.breakUntil
  }

  onEvent(e: EyeEvent, now: number): Nudge[] {
    if (e.type === 'back_ok') {
      this.close = false
      this.hintAt = null
      if (this.fullSince !== null) {
        this.fullSince = null
        return this.inBreak(now) ? [] : [{ action: 'close', signal: 'too_close', praise: true }]
      }
      return []
    }
    if (this.inBreak(now)) {
      if (e.type === 'too_close') this.close = true
      return []
    }
    if (e.type === 'too_close') {
      this.close = true
      this.calmReset(now)
      this.strikes.push(now)
      this.lastStrikeAt = now
      this.prune(now)
      if (this.fullSince !== null) return [] // already on the full screen
      if (this.strikes.length >= this.cfg.strikesForBreak) return this.startBreak(now)
      if (this.level === 0) {
        this.level = 1
        this.hintAt = now
        this.linePlaying = false
        this.hintCapAt = now + this.cfg.hintMaxMs
        return [{ action: 'hint', signal: 'too_close' }]
      }
      return this.openFull(now)
    }
    if (SOFT.includes(e.type)) {
      if (this.fullSince !== null) return []
      if (e.type === 'low_blink') return [{ action: 'hint', signal: 'low_blink' }] // banner (decision 2026-11-22)
      return [{ action: 'rest', signal: e.type as 'long_stare' | 'eyes_tired' }]
    }
    return []
  }

  /**
   * Too close, decision 2026-11-28: Looka in the corner says her line, and the full screen comes 5 s AFTER the line
   * ends (if the child is still too close). The UI calls hintLineStarted when the line starts (the count waits) and
   * hintLineEnded when it ends, fails or is not played (voice off, blocked, stopped). If the end never comes, the
   * full screen comes hintMaxMs after the hint. Without any call the 5 s count from the hint. Only while a
   * too_close hint is waiting. Same in AlertPolicy.kt.
   */
  hintLineStarted(): void {
    if (this.hintAt !== null) this.linePlaying = true
  }

  hintLineEnded(now: number): void {
    if (this.hintAt === null) return
    this.linePlaying = false
    if (now > this.hintAt) this.hintAt = now
  }

  /** Once per second. `reliable` = the face is seen well (EyeState.reliable). */
  tick(now: number, reliable: boolean): Nudge[] {
    const dt = this.lastTick === null ? 0 : Math.max(0, now - this.lastTick)
    this.lastTick = now
    if (this.breakUntil !== null && now >= this.breakUntil) {
      // after the break: a fresh start
      this.breakUntil = null
      this.level = 0
      this.strikes = []
      this.fulls = []
      this.hintAt = null
      this.fullSince = null
    }
    if (this.inBreak(now)) return []
    if (!reliable) {
      // principle 1: nothing escalates on a face we do not see well; the timers wait
      this.unreliableFor += dt
      if (this.hintAt !== null) {
        this.hintAt += dt
        this.hintCapAt += dt
      }
      if (this.fullSince !== null) {
        this.fullSince += dt
        if (this.unreliableFor >= this.cfg.leftCameraMs) {
          this.fullSince = null
          this.close = false
          return [{ action: 'close', signal: 'too_close', praise: false }]
        }
      }
      return []
    }
    this.unreliableFor = 0
    if (this.fullSince !== null && this.close && now - this.fullSince >= this.cfg.complyMs) return this.startBreak(now)
    const waited = this.hintAt !== null && !this.linePlaying && now - this.hintAt >= this.cfg.hintToFullMs
    if (this.hintAt !== null && this.close && (waited || now >= this.hintCapAt)) {
      this.hintAt = null
      this.level = 2
      return this.openFull(now)
    }
    return []
  }

  private openFull(now: number): Nudge[] {
    this.prune(now)
    if (this.fulls.length >= this.cfg.maxFullPerHour) return this.startBreak(now)
    this.level = 2
    this.hintAt = null
    this.fulls.push(now)
    this.fullSince = now
    return [{ action: 'full', signal: 'too_close' }]
  }

  private startBreak(now: number): Nudge[] {
    this.fullSince = null
    this.hintAt = null
    this.breakUntil = now + this.cfg.breakSeconds * 1000
    const activity = this.breaks % BREAK_ACTIVITY_COUNT
    this.breaks += 1
    return [{ action: 'break', activity, seconds: this.cfg.breakSeconds }]
  }

  private calmReset(now: number) {
    if (this.lastStrikeAt !== null && now - this.lastStrikeAt >= this.cfg.calmResetMs) {
      this.level = 0
      this.strikes = []
    }
  }

  private prune(now: number) {
    this.strikes = this.strikes.filter((t) => now - t < this.cfg.strikeWindowMs)
    this.fulls = this.fulls.filter((t) => now - t < this.cfg.fullWindowMs)
  }
}
