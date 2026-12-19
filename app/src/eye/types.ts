// Types of docs/CONTRACT.md v0.1 (draft). Do NOT change the shapes here without
// changing the contract first (both members must agree).
// Anything marked "not in contract" is an assumption the mock needs; it is listed
// in PROJECT.md for the CONTRACT v0.2 discussion.

import type { PluginListenerHandle } from '@capacitor/core'
import type { Nudge } from './alertPolicy.ts'

/** §1 Live state, about once per second (Capacitor event `eyeState`). */
export type EyeReason = 'no_face' | 'head_angle' | 'dark' | 'blur' | 'reflection'

export type EyeState = {
  t: number // unix ms
  reliable: boolean // quality guard: false -> UI must not judge anything
  reason?: EyeReason
  distanceCm: number | null // null when not reliable
  blinkRatePerMin: number | null // rolling 60 s window
  blinkBaselinePerMin: number | null // child's own baseline this session
  staringSec: number // seconds since last blink
  posture: 'sitting' | 'tilted' | 'lying' | 'unknown'
  lighting: 'ok' | 'dark'
  sessionMin: number // current screen session length
  visualLoad: number // 0-100 daily visual-load index
  /** NOT in CONTRACT v0.2 — draft (Menna 2026-11-28, Shaimaa to confirm): Looka's eye battery 0-100
   *  (eye/eyeBattery.ts; Android EyeBattery.kt). Optional so an older plugin still type-checks. */
  eyeBattery?: number
  /** CONTRACT §5.1 (agreed 2026-11-30, Kotlin not built yet): optional until the plugin sends them;
   *  the web works them out meanwhile (eye/confidence.ts). */
  confidence?: 'confident' | 'not_sure' | 'not_visible' | 'monitoring_blocked'
  distanceCalibrated?: boolean
  /** Menna 2026-12-14: not in CONTRACT yet — optional until confirmed with Shaimaa. */
  baselineState?: 'LEARNING' | 'PROVISIONAL' | 'STABLE'
}

/** §2 Events, when the decision engine fires (Capacitor event `eyeEvent`). */
export type EyeEventType =
  | 'too_close' // distance < 30 cm for >= N s (persistence)
  | 'back_ok' // returned to a safe distance
  | 'low_blink' // blink rate clearly below the child's baseline
  | 'long_stare' // staringSec over threshold
  | 'eyes_tired' // combined indicator -> shorter / audio-only content
  | 'eyes_closed_ok' // used by in-story "close your eyes" breaks

export type EyeEvent = {
  t: number
  type: EyeEventType
  value?: number // e.g. distanceCm for too_close
}

/** §4 Daily summary for the parent view (only this and schedules go to Firebase). */
export type DailySummary = {
  date: string // YYYY-MM-DD
  screenMin: number
  eyeBreaks: { done: number; planned: number }
  tooCloseAlerts: number
  longestSessionMin: number
  visualLoad: 'low' | 'medium' | 'high'
  storiesFinished: number
}

/** CONTRACT §5.3 `calibrate()` result. `not_running` / `replaced` come from the Android plugin and are not in §5.3. */
export type CalibrateResult =
  | { ok: true; samples: number }
  | { ok: false; error: 'bad_distance' | 'not_enough_samples' | 'not_reliable' | 'timeout' | 'not_running' | 'replaced' }

/**
 * §3 Commands, UI -> Part A. Capacitor plugin `LookaEye`.
 * The contract names the methods but not all argument/return types; where it is
 * silent the types below are assumptions (marked).
 */
export type LookaEyePlugin = {
  start(): Promise<void>
  stop(): Promise<void>
  /** CONTRACT §5.14 draft (needs Shaimaa's OK): apps where the eye alerts stay off. Optional (older plugins). */
  setExceptions?(o: { packages: string[] }): Promise<void>
  /** CONTRACT §5.14 draft: launcher apps on the phone. Android resolves `{ apps }`. */
  getInstalledApps?(): Promise<{ label: string; package: string }[] | { apps: { label: string; package: string }[] }>
  /** CONTRACT §5.3 (agreed 2026-11-30): always resolves; check `ok`. */
  calibrate(options: { knownDistanceCm: number }): Promise<CalibrateResult>
  /** Between children: clears the saved distance calibration (native iris scale), so distance goes back to the
   *  automatic focal-length formula and distanceCalibrated becomes false. Optional (older plugins). */
  clearCalibration?(): Promise<void>
  /** HH:mm, local time. */
  /** studyOn / sleepOn: the parent's on/off switch per transition (CONTRACT v0.2 §5.9, agreed 2026-11-22). Missing = true. */
  setSchedule(options: { studyAt: string; sleepAt: string; studyOn?: boolean; sleepOn?: boolean }): Promise<void>
  /** not in contract: `kind` values */
  showAlert(options: { kind: string }): Promise<void>
  /** not in contract: `level` range (assumed 0 = normal ... 1 = darkest) */
  dim(options: { level: number }): Promise<void>
  /** not in contract: `reason` values */
  lock(options: { reason: string }): Promise<void>
  /** PIN is verified locally. Not in contract: the return shape. */
  /** lockedForMs > 0: too many wrong tries, the PIN is refused for that long (pinRules.ts) */
  unlock(options: { pin: string }): Promise<{ unlocked: boolean; lockedForMs?: number }>
  /** T0 numeric signal log (numbers only, never images). Optional; Android only. */
  setSignalLog?(options: { on: boolean }): Promise<void>
  getSignalLogInfo?(): Promise<{
    on: boolean
    dir: string
    files: number
    bytes: number
    /** which blink detector runs (read-only, Android; not in CONTRACT) */
    detector?: { main: string; shadow?: string; fallback?: string; note?: string }
  }>
  /** Skip one transition (ms) — the one already running when the setup ends (Menna 2026-11-28). Optional. */
  skipTransition?(options: { at: number }): Promise<void>
  /** NOT in CONTRACT v0.1 — proposed for v0.2: the parent sets / changes the PIN (stored natively,
   *  hashed; never logged). Optional so a plugin without it still type-checks; the UI checks for it. */
  setPin?(options: { pin: string }): Promise<void>
  /** NOT in CONTRACT v0.1 — v0.2 draft (§5.5, added by Menna, Shaimaa to confirm): is the native lock on?
   *  Lets the web lock page close when the parent already unlocked the native lock overlay. Optional. */
  /** lastUnlockMs: wall-clock ms of the last right PIN on the phone (0 = never) */
  getLockState?(): Promise<{ locked: boolean; lastUnlockMs?: number }>
  /** NOT in CONTRACT v0.1 — v0.2 draft (§5.6, Menna 2026-11-21, Shaimaa to confirm): spoken alerts on / off
   *  (the parent's choice), so the native overlays play Looka's clip or stay silent. Optional. */
  setVoiceAlerts?(options: { on: boolean }): Promise<void>
  /** NOT in CONTRACT v0.1 — v0.2 draft (§5.7, Menna 2026-11-21, Shaimaa to confirm): boy or girl, so the native
   *  overlays use «بص» / «بصّي» and the matching voice clip. The name is NOT sent (it stays in the web view). */
  setChildProfile?(options: { gender: 'boy' | 'girl' }): Promise<void>
  /** CONTRACT §5.15 (proposed, needs Shaimaa's OK): receipts of alerts raised in the background; not deleted by
   *  this call. The web saves them, then acks the saved ids (eye/nativeReceipts.ts). Optional (older plugins). */
  getPendingReceipts?(): Promise<{ receipts: unknown[] }>
  ackReceipts?(o: { ids: string[] }): Promise<void>
  addListener(
    eventName: 'eyeState',
    listener: (state: EyeState) => void,
  ): Promise<PluginListenerHandle>
  addListener(
    eventName: 'eyeEvent',
    listener: (event: EyeEvent) => void,
  ): Promise<PluginListenerHandle>
  /** What the child should see (alert policy T5, eye/alertPolicy.ts; Android: AlertPolicy.kt). Not in CONTRACT v0.2. */
  addListener(
    eventName: 'eyeNudge',
    listener: (nudge: Nudge) => void,
  ): Promise<PluginListenerHandle>
}

