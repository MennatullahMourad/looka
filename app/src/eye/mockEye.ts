// Mock of the Kotlin `LookaEye` Capacitor plugin (docs/CONTRACT.md §3).
// Same method names and the same `eyeState` / `eyeEvent` payload shapes, so every
// screen can be built and demoed before the real models exist.
// Used on the web (dev, Safari). On Android the real plugin replaces it (see client.ts).

import { createPinGuard } from '../lib/pinRules.ts'
import type { PluginListenerHandle } from '@capacitor/core'
import { MockEyeEngine, type EngineConfig, type Scenario } from './engine.ts'
import type { EyeEvent, EyeState, LookaEyePlugin } from './types.ts'
import { EyeBattery } from './eyeBattery.ts'
import { LONG_BREAK, LongBreak } from './longBreak.ts'
import { REST_CONTENT } from '../lib/alertContent.ts'
import { AlertPolicy, type Nudge } from './alertPolicy.ts'

export type MockCall = { method: string; args: unknown; t: number }

export type MockEye = LookaEyePlugin & {
  setScenario(scenario: Scenario): void
  getScenario(): Scenario
  /** Simulate the child closing the eyes during an in-story break. */
  triggerEyesClosed(): void
  /** Looka's too_close line started / ended: the web policy counts from its end (eye/hintLine.ts). */
  hintLineStarted(): void
  hintLineEnded(): void
  /** Commands the UI sent (for the dev panel and tests). */
  readonly calls: readonly MockCall[]
  /** Set the parent PIN that `unlock` accepts (default '0000'). */
  setPin(options: { pin: string }): Promise<void>
}

export type MockEyeOptions = {
  config?: Partial<EngineConfig>
  seed?: number
  /** Real milliseconds per simulated second (default 1000; lower = faster demo). */
  tickMs?: number
}

export function createMockEye(options: MockEyeOptions = {}): MockEye {
  const engine = new MockEyeEngine({ config: options.config, seed: options.seed })
  const tickMs = options.tickMs ?? 1000
  // Each registration is its own object: the same function registered twice (React's
  // setState is stable) must stay two registrations, and removing one must not drop the other.
  const stateListeners = new Set<{ fn: (s: EyeState) => void }>()
  const eventListeners = new Set<{ fn: (e: EyeEvent) => void }>()
  const nudgeListeners = new Set<{ fn: (n: Nudge) => void }>()
  const policy = new AlertPolicy()
  let simMs = 0 // simulated clock for the policy (one engine step = 1 s)
  let tickedAt = 0 // real time of the last step, to place a line end between two steps
  const battery = new EyeBattery(100, 0) // Looka's eye battery on the same simulated clock
  const longBreak = new LongBreak() // v2 5-minute long break, same clock
  const calls: MockCall[] = []
  let timer: ReturnType<typeof setInterval> | null = null
  let pin = '000000'
  const guard = createPinGuard()

  const log = (method: string, args: unknown) => calls.push({ method, args, t: Date.now() })

  const tick = () => {
    const { state, events } = engine.step(1)
    simMs += 1000
    tickedAt = Date.now()
    events.forEach((e) => longBreak.onEvent(e.type, simMs))
    const fromPolicy = [...events.flatMap((e) => policy.onEvent(e, simMs)), ...policy.tick(simMs, state.reliable)]
    let nudges: Nudge[] = longBreak.active(simMs) ? [] : fromPolicy
    for (const n of nudges) if (n.action === 'break') longBreak.onNudge('break', simMs, n.seconds)
    for (const n of nudges) {
      if (n.action === 'break') battery.startRest(n.seconds, simMs)
      if (n.action === 'rest') battery.startRest(REST_CONTENT[n.signal].seconds, simMs)
      if (n.action === 'hint' || n.action === 'full' || n.action === 'rest') battery.onAlert()
    }
    if (longBreak.active(simMs)) battery.startRest(2, simMs)
    state.eyeBattery = battery.onSecond(state, simMs)
    const d = new Date()
    const day = `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`
    const reason = longBreak.onSecond(state, state.eyeBattery, simMs, day)
    if (reason !== null) {
      nudges = [...nudges.filter((n) => n.action !== 'break'), { action: 'longBreak', reason, seconds: LONG_BREAK.seconds }]
      battery.startRest(LONG_BREAK.seconds, simMs)
    }
    stateListeners.forEach((l) => l.fn(state))
    events.forEach((e) => eventListeners.forEach((l) => l.fn(e)))
    nudges.forEach((n) => nudgeListeners.forEach((l) => l.fn(n)))
  }

  const handle = (remove: () => void): PluginListenerHandle => ({
    remove: () => {
      remove()
      return Promise.resolve()
    },
  })

  const addListener: LookaEyePlugin['addListener'] = (
    eventName: 'eyeState' | 'eyeEvent' | 'eyeNudge',
    listener: ((s: EyeState) => void) | ((e: EyeEvent) => void) | ((n: Nudge) => void),
  ) => {
    if (eventName === 'eyeNudge') {
      const entry = { fn: listener as (n: Nudge) => void }
      nudgeListeners.add(entry)
      return Promise.resolve(handle(() => nudgeListeners.delete(entry)))
    }
    if (eventName === 'eyeState') {
      const entry = { fn: listener as (s: EyeState) => void }
      stateListeners.add(entry)
      return Promise.resolve(handle(() => stateListeners.delete(entry)))
    }
    const entry = { fn: listener as (e: EyeEvent) => void }
    eventListeners.add(entry)
    return Promise.resolve(handle(() => eventListeners.delete(entry)))
  }

  return {
    start() {
      log('start', undefined)
      if (timer === null) timer = setInterval(tick, tickMs)
      return Promise.resolve()
    },
    stop() {
      log('stop', undefined)
      if (timer !== null) clearInterval(timer)
      timer = null
      return Promise.resolve()
    },
    calibrate(args) {
      log('calibrate', args)
      return Promise.resolve({ ok: true as const, samples: 30 })
    },
    clearCalibration() {
      log('clearCalibration', undefined)
      return Promise.resolve()
    },
    setSchedule(args) {
      log('setSchedule', args)
      return Promise.resolve()
    },
    showAlert(args) {
      log('showAlert', args)
      return Promise.resolve()
    },
    dim(args) {
      log('dim', args)
      return Promise.resolve()
    },
    lock(args) {
      log('lock', args)
      return Promise.resolve()
    },
    unlock(args) {
      log('unlock', { pin: '****' }) // never log a PIN
      const r = guard.check(args.pin === pin)
      return Promise.resolve({ unlocked: r.ok, lockedForMs: r.lockedForMs })
    },
    skipTransition(args) {
      log('skipTransition', args)
      return Promise.resolve()
    },
    setPin(args) {
      log('setPin', { pin: '****' }) // never log a PIN
      pin = args.pin
      return Promise.resolve()
    },
    setVoiceAlerts(args) {
      log('setVoiceAlerts', args)
      return Promise.resolve()
    },
    setChildProfile(args) {
      log('setChildProfile', args)
      return Promise.resolve()
    },
    addListener,
    setScenario: (s) => engine.setScenario(s),
    getScenario: () => engine.getScenario(),
    triggerEyesClosed: () => engine.triggerEyesClosed(),
    hintLineStarted: () => policy.hintLineStarted(),
    hintLineEnded: () => policy.hintLineEnded(simMs + Math.min(999, ((Date.now() - tickedAt) * 1000) / tickMs)),
    get calls() {
      return calls
    },

  }
}
