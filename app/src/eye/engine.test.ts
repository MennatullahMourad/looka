import { describe, expect, it } from 'vitest'
import { MockEyeEngine, type Scenario } from './engine.ts'
import type { EyeEvent, EyeEventType, EyeState } from './types.ts'

type Step = { state: EyeState; events: EyeEvent[] }

/** Run `seconds` one-second steps in `scenario`; returns every step. */
function run(engine: MockEyeEngine, scenario: Scenario, seconds: number): Step[] {
  engine.setScenario(scenario)
  const out: Step[] = []
  for (let i = 0; i < seconds; i++) out.push(engine.step(1))
  return out
}

const ofType = (steps: Step[], type: EyeEventType) =>
  steps.flatMap((s) => s.events).filter((e) => e.type === type)

describe('MockEyeEngine follows the CONTRACT rules', () => {
  it('relaxed child: no alerts of any kind, for 20 different seeds x 10 minutes', () => {
    // The mock blinks regularly on purpose (see engine.ts), so a relaxed child must be silent.
    for (let seed = 1; seed <= 20; seed++) {
      const steps = run(new MockEyeEngine({ seed }), 'relaxed', 600)
      expect(steps.flatMap((s) => s.events), `seed ${seed}`).toEqual([])
    }
  })

  it('low_blink is never judged before a full rolling window has passed', () => {
    const steps = run(new MockEyeEngine({ seed: 1 }), 'low_blink', 59)
    expect(ofType(steps, 'low_blink')).toHaveLength(0)
    expect(ofType(steps, 'eyes_tired')).toHaveLength(0)
  })

  it('too_close needs persistence (3 s by default) and reports the distance', () => {
    const steps = run(new MockEyeEngine({ seed: 1 }), 'too_close', 5)
    expect(steps[0]?.events).toEqual([])
    expect(steps[1]?.events).toEqual([])
    const fired = ofType(steps, 'too_close')
    expect(fired).toHaveLength(1)
    expect(fired[0]?.value).toBeLessThan(30)
  })

  it('too_close respects the cooldown between alerts', () => {
    const steps = run(new MockEyeEngine({ seed: 1 }), 'too_close', 30)
    // fires at second 3, then not again until 20 s later (second 23)
    expect(ofType(steps, 'too_close')).toHaveLength(2)
  })

  it('back_ok fires once after the child moves back', () => {
    const engine = new MockEyeEngine({ seed: 1 })
    run(engine, 'too_close', 5)
    const after = run(engine, 'relaxed', 5)
    expect(ofType(after, 'back_ok')).toHaveLength(1)
  })

  it('quality gate: nothing is judged while reliable=false', () => {
    const steps = run(new MockEyeEngine({ seed: 3 }), 'unreliable', 90)
    for (const { state, events } of steps) {
      expect(state.reliable).toBe(false)
      expect(state.reason).toBe('dark')
      expect(state.distanceCm).toBeNull()
      expect(state.blinkRatePerMin).toBeNull()
      expect(events).toEqual([])
    }
  })

  it('quality gate: an unreliable second resets persistence', () => {
    const engine = new MockEyeEngine({ seed: 1 })
    run(engine, 'too_close', 2)
    run(engine, 'unreliable', 1)
    const steps = run(engine, 'too_close', 2)
    expect(ofType(steps, 'too_close')).toHaveLength(0) // needs 3 fresh seconds
    expect(ofType(run(engine, 'too_close', 1), 'too_close')).toHaveLength(1)
  })

  it('low_blink and eyes_tired appear only after the rate really drops below baseline', () => {
    const engine = new MockEyeEngine({ seed: 5 })
    run(engine, 'relaxed', 60) // fill the rolling window with normal blinking
    const steps = run(engine, 'low_blink', 150)
    const low = ofType(steps, 'low_blink')
    expect(low.length).toBeGreaterThan(0)
    for (const e of low) expect(e.value).toBeLessThan(16 * 0.6)
    expect(ofType(steps, 'eyes_tired').length).toBeGreaterThan(0)
  })

  it('long_stare fires when no blink for the limit', () => {
    const steps = run(new MockEyeEngine({ seed: 2 }), 'long_stare', 40)
    const stare = ofType(steps, 'long_stare')
    expect(stare.length).toBeGreaterThan(0)
    expect(stare[0]?.value).toBeGreaterThanOrEqual(30)
  })

  it('eyes_closed_ok follows triggerEyesClosed, but not while unreliable', () => {
    const engine = new MockEyeEngine({ seed: 1 })
    run(engine, 'relaxed', 2)
    engine.triggerEyesClosed()
    expect(ofType(run(engine, 'relaxed', 1), 'eyes_closed_ok')).toHaveLength(1)

    engine.triggerEyesClosed()
    expect(ofType(run(engine, 'unreliable', 2), 'eyes_closed_ok')).toHaveLength(0)
  })

  it('is deterministic for the same seed', () => {
    const a = run(new MockEyeEngine({ seed: 9, startMs: 0 }), 'relaxed', 30)
    const b = run(new MockEyeEngine({ seed: 9, startMs: 0 }), 'relaxed', 30)
    expect(a).toEqual(b)
  })

  it('states keep the contract ranges', () => {
    const steps = run(new MockEyeEngine({ seed: 4 }), 'relaxed', 120)
    for (const { state } of steps) {
      expect(state.visualLoad).toBeGreaterThanOrEqual(0)
      expect(state.visualLoad).toBeLessThanOrEqual(100)
      expect(state.staringSec).toBeGreaterThanOrEqual(0)
      expect(state.t).toBeGreaterThan(0)
    }
  })
})

