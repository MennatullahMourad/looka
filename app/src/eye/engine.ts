// Pure, deterministic simulation of Part A's output (no timers, no DOM), so it can be
// unit-tested and driven by the mock emitter. It is NOT the real decision engine:
// thresholds here are mock defaults, the real numbers live in PROJECT.md -> Decisions.
//
// It follows the rules every event already respects (docs/CONTRACT.md Â§2):
// persistence, quality gate (no events while reliable=false), cooldown.
//
// Blinks here are deliberately REGULAR (spacing +-20 %), so demos stay calm and a
// "relaxed" child never triggers a false alarm. Real children blink irregularly
// (inter-blink interval CV about 1.2 in the Cilia data, see PROJECT.md), which is why
// the real estimator needs a baseline, persistence and an "abstain" state. How often a
// real detector false-alarms is studied in ml/blink/detect_sim, not here.

import type { EyeEvent, EyeEventType, EyeReason, EyeState } from './types.ts'

export type Scenario =
  | 'relaxed' // healthy distance and blinking
  | 'too_close' // phone held close
  | 'low_blink' // blink rate drops under the child's baseline
  | 'long_stare' // eyes open, no blinks
  | 'unreliable' // quality guard says "do not judge"
  | 'tired' // low blink rate and long stares together

export type EngineConfig = {
  tooCloseCm: number
  persistenceSec: number
  cooldownSec: number
  lowBlinkRatio: number // low_blink when rate < baseline * ratio
  staringLimitSec: number
  baselinePerMin: number
  windowSec: number // rolling blink-rate window (contract: 60 s)
  unreliableReason: EyeReason
}

export const DEFAULT_CONFIG: EngineConfig = {
  tooCloseCm: 30,
  persistenceSec: 3,
  cooldownSec: 20,
  lowBlinkRatio: 0.6,
  staringLimitSec: 30,
  baselinePerMin: 16, // mock value only
  windowSec: 60,
  unreliableReason: 'dark',
}

/** Small seeded RNG (mulberry32) so tests and demos are repeatable. */
export function makeRng(seed: number): () => number {
  let a = seed >>> 0
  return () => {
    a = (a + 0x6d2b79f5) >>> 0
    let t = a
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

const round1 = (x: number) => Math.round(x * 10) / 10

export class MockEyeEngine {
  readonly config: EngineConfig
  private rng: () => number
  private scenario: Scenario = 'relaxed'
  private startMs: number
  private elapsedSec = 0
  private blinkTimes: number[] = [] // elapsed seconds of simulated blinks
  private lastBlinkSec = 0
  private nextBlinkAt: number // elapsed second of the next simulated blink (Infinity = none)
  private tooCloseFor = 0
  private lowBlinkFor = 0
  private lastFired: Partial<Record<EyeEventType, number>> = {}
  private tooCloseAlertOpen = false
  private pendingEyesClosed = false

  constructor(options: { config?: Partial<EngineConfig>; seed?: number; startMs?: number } = {}) {
    this.config = { ...DEFAULT_CONFIG, ...options.config }
    this.rng = makeRng(options.seed ?? 1)
    this.startMs = options.startMs ?? Date.now()
    this.nextBlinkAt = this.blinkInterval(this.config.baselinePerMin)
  }

  /** Seconds between two simulated blinks at `ratePerMin` (regular, +-20 % jitter). */
  private blinkInterval(ratePerMin: number): number {
    return (60 / ratePerMin) * (0.8 + this.rng() * 0.4)
  }

  setScenario(scenario: Scenario): void {
    this.scenario = scenario
  }

  getScenario(): Scenario {
    return this.scenario
  }

  /** What Part A does when the child closes the eyes during an in-story break. */
  triggerEyesClosed(): void {
    this.pendingEyesClosed = true
  }

  /** Advance the simulation by `dtSec` and return the new state plus fired events. */
  step(dtSec = 1): { state: EyeState; events: EyeEvent[] } {
    const c = this.config
    this.elapsedSec += dtSec
    const now = this.elapsedSec
    const t = this.startMs + Math.round(now * 1000)
    const s = this.scenario

    const reliable = s !== 'unreliable'

    // distance
    let distance = 38 + (this.rng() - 0.5) * 4
    if (s === 'too_close') distance = 24 + (this.rng() - 0.5) * 3
    if (s === 'tired') distance = 33 + (this.rng() - 0.5) * 3

    // blinks: the scenario sets the true blink rate; blinks are placed regularly
    let trueRate = c.baselinePerMin
    if (s === 'low_blink') trueRate = c.baselinePerMin * 0.35
    if (s === 'tired') trueRate = c.baselinePerMin * 0.4
    if (s === 'long_stare') trueRate = 0
    if (trueRate <= 0) {
      this.nextBlinkAt = Infinity
    } else {
      if (this.nextBlinkAt === Infinity) this.nextBlinkAt = now + this.blinkInterval(trueRate)
      while (this.nextBlinkAt <= now) {
        this.blinkTimes.push(this.nextBlinkAt)
        this.lastBlinkSec = this.nextBlinkAt
        this.nextBlinkAt += this.blinkInterval(trueRate)
      }
    }
    this.blinkTimes = this.blinkTimes.filter((b) => b > now - c.windowSec)
    const windowUsed = Math.min(now, c.windowSec)
    const blinkRate = windowUsed >= 10 ? (this.blinkTimes.length * 60) / windowUsed : null

    const state: EyeState = {
      t,
      reliable,
      distanceCm: reliable ? round1(distance) : null,
      blinkRatePerMin: reliable && blinkRate !== null ? round1(blinkRate) : null,
      blinkBaselinePerMin: c.baselinePerMin,
      staringSec: reliable ? Math.round(now - this.lastBlinkSec) : 0,
      posture: reliable ? 'sitting' : 'unknown',
      lighting: !reliable && c.unreliableReason === 'dark' ? 'dark' : 'ok',
      sessionMin: round1(now / 60),
      visualLoad: Math.min(100, Math.round(10 + now / 30)),
    }
    if (!reliable) state.reason = c.unreliableReason

    const events = this.decide(state, dtSec, now)
    return { state, events }
  }

  private cooledDown(type: EyeEventType, now: number): boolean {
    const last = this.lastFired[type]
    return last === undefined || now - last >= this.config.cooldownSec
  }

  private fire(type: EyeEventType, now: number, t: number, value?: number): EyeEvent {
    this.lastFired[type] = now
    return value === undefined ? { t, type } : { t, type, value }
  }

  private decide(state: EyeState, dtSec: number, now: number): EyeEvent[] {
    const c = this.config
    const events: EyeEvent[] = []

    // Quality gate: never fire while reliable=false, and forget partial persistence.
    if (!state.reliable) {
      this.tooCloseFor = 0
      this.lowBlinkFor = 0
      this.pendingEyesClosed = false
      return events
    }

    // too_close / back_ok
    if (state.distanceCm !== null && state.distanceCm < c.tooCloseCm) {
      this.tooCloseFor += dtSec
      if (this.tooCloseFor >= c.persistenceSec && this.cooledDown('too_close', now)) {
        events.push(this.fire('too_close', now, state.t, state.distanceCm))
        this.tooCloseAlertOpen = true
      }
    } else {
      this.tooCloseFor = 0
      if (this.tooCloseAlertOpen && state.distanceCm !== null && state.distanceCm >= c.tooCloseCm + 2) {
        events.push({ t: state.t, type: 'back_ok', value: state.distanceCm })
        this.tooCloseAlertOpen = false
      }
    }

    // low_blink (needs a full rolling window first), then eyes_tired when it persists
    const lowBlink =
      now >= c.windowSec && // judge only after a full rolling window
      state.blinkRatePerMin !== null &&
      state.blinkBaselinePerMin !== null &&
      state.blinkRatePerMin < state.blinkBaselinePerMin * c.lowBlinkRatio
    if (lowBlink) {
      this.lowBlinkFor += dtSec
      if (this.lowBlinkFor >= c.persistenceSec && this.cooledDown('low_blink', now)) {
        events.push(this.fire('low_blink', now, state.t, state.blinkRatePerMin ?? undefined))
      }
      if (this.lowBlinkFor >= c.persistenceSec * 2 && this.cooledDown('eyes_tired', now)) {
        events.push(this.fire('eyes_tired', now, state.t))
      }
    } else {
      this.lowBlinkFor = 0
    }

    // long_stare
    if (state.staringSec >= c.staringLimitSec && this.cooledDown('long_stare', now)) {
      events.push(this.fire('long_stare', now, state.t, state.staringSec))
    }

    // in-story "close your eyes" break
    if (this.pendingEyesClosed) {
      this.pendingEyesClosed = false
      events.push({ t: state.t, type: 'eyes_closed_ok' })
    }

    return events
  }
}

