import { describe, expect, it } from 'vitest'
import { batteryMood, drainFactor, EyeBattery } from './eyeBattery.ts'

const normal = { reliable: true, reason: undefined, distanceCm: 40, blinkRatePerMin: 15, blinkBaselinePerMin: 15, lighting: 'ok' as const }
const T0 = 1_700_000_000_000

function run(b: EyeBattery, s: Parameters<typeof drainFactor>[0], seconds: number, startMs: number) {
  let level = 0
  for (let i = 1; i <= seconds; i++) level = b.onSecond(s, startMs + i * 1000)
  return level
}

describe('drainFactor', () => {
  it('normal use is 1, closeness and low blink add up, no face is 0', () => {
    expect(drainFactor(normal)).toBe(1)
    expect(drainFactor({ ...normal, distanceCm: 25 })).toBe(2)
    expect(drainFactor({ ...normal, distanceCm: 15 })).toBe(3)
    expect(drainFactor({ ...normal, blinkRatePerMin: 6 })).toBe(1.5)
    expect(drainFactor({ ...normal, lighting: 'dark' })).toBeCloseTo(1.3)
    expect(drainFactor({ ...normal, reliable: false, reason: 'no_face', distanceCm: null })).toBe(0)
    expect(drainFactor({ ...normal, reliable: false, reason: 'head_angle', distanceCm: null })).toBe(1)
  })
})

describe('EyeBattery', () => {
  it('normal use empties it in 90 minutes', () => {
    const b = new EyeBattery(100, T0)
    expect(run(b, normal, 45 * 60, T0)).toBe(50)
    expect(run(new EyeBattery(100, T0), normal, 90 * 60, T0)).toBe(0)
  })
  it('too close empties it twice as fast', () => {
    expect(run(new EyeBattery(100, T0), { ...normal, distanceCm: 25 }, 45 * 60, T0)).toBe(0)
  })
  it('each alert takes 5', () => {
    const b = new EyeBattery(50, T0)
    b.onAlert()
    b.onAlert()
    expect(Math.round(b.level)).toBe(40)
  })
  it('a 2-minute break gives back half', () => {
    const b = new EyeBattery(20, T0)
    b.startRest(120, T0)
    expect(run(b, normal, 120, T0)).toBe(70)
  })
  it('away from the phone fills it in 10 minutes, also across a screen-off gap', () => {
    const away = { ...normal, reliable: false, reason: 'no_face' as const, distanceCm: null }
    expect(run(new EyeBattery(0, T0), away, 5 * 60, T0)).toBe(50)
    const b = new EyeBattery(0, T0)
    expect(b.onSecond(normal, T0 + 6 * 60_000)).toBe(60) // 6 min screen off, then one second of use
  })
  it('stays in 0..100 and survives storage', () => {
    const b = new EyeBattery(100, T0)
    b.startRest(600, T0)
    expect(run(b, normal, 60, T0)).toBe(100)
    const back = EyeBattery.parse(b.stored())
    expect(Math.round(back.level)).toBe(100)
    expect(EyeBattery.parse('junk').level).toBe(100)
  })
  it('moods', () => {
    expect([80, 30, 12, 5].map(batteryMood)).toEqual(['good', 'ok', 'tired', 'empty'])
  })
})
