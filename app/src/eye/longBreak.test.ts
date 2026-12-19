import { describe, expect, it } from 'vitest'
import { LONG_BREAK, LongBreak } from './longBreak.ts'

const S = 1000
const MIN = 60 * S
const DAY = '2026-11-28'
const ok = { reliable: true, reason: undefined, distanceCm: 40 }
const close = { ...ok, distanceCm: 25 }
const away = { reliable: false, reason: 'no_face' as const, distanceCm: null }

/** seconds from..to (ms); returns the first reason seen */
function run(lb: LongBreak, s: typeof ok | typeof away, from: number, to: number, battery: number | null = 80, day = DAY) {
  for (let t = from; t <= to; t += S) {
    const r = lb.onSecond(s, battery, t, day)
    if (r) return { r, t }
  }
  return null
}

describe('long break (5 min)', () => {
  it('a 2nd break within 30 min becomes the long break at once', () => {
    const lb = new LongBreak()
    lb.onNudge('break', 0)
    expect(run(lb, ok, 0, 10 * MIN)).toBeNull()
    lb.onNudge('break', 10 * MIN)
    expect(run(lb, ok, 10 * MIN, 10 * MIN)).toEqual({ r: 'two_breaks', t: 10 * MIN })
    expect(lb.reason).toBe('two_breaks')
    expect(lb.secondsLeft(10 * MIN)).toBe(300)
    expect(lb.active(10 * MIN + 299 * S)).toBe(true)
    expect(lb.active(10 * MIN + 300 * S)).toBe(false)
  })
  it('eyes still tired right after a break', () => {
    const lb = new LongBreak()
    lb.onNudge('break', 0)
    expect(run(lb, ok, 0, 3 * MIN, 60)).toBeNull()
    expect(run(lb, ok, 3 * MIN, 4 * MIN, 20)).toEqual({ r: 'after_break', t: 3 * MIN })
  })
  it('too close 5 min in total within 15 min', () => {
    const lb = new LongBreak()
    expect(run(lb, close, 0, 298 * S)).toBeNull()
    expect(run(lb, close, 299 * S, 299 * S)).toEqual({ r: 'close_long', t: 299 * S }) // the 300th second
  })
  it('3 long stares in 10 min', () => {
    const lb = new LongBreak()
    lb.onEvent('long_stare', 0)
    lb.onEvent('long_stare', 4 * MIN)
    expect(run(lb, ok, 0, 5 * MIN)).toBeNull()
    lb.onEvent('long_stare', 8 * MIN)
    expect(run(lb, ok, 8 * MIN, 8 * MIN)).toEqual({ r: 'stares', t: 8 * MIN })
  })
  it('90 min of use, reset by 5 min away', () => {
    const lb = new LongBreak()
    expect(run(lb, ok, 0, 60 * MIN)).toBeNull()
    expect(run(lb, away, 60 * MIN + S, 65 * MIN + S)).toBeNull()
    expect(run(lb, ok, 65 * MIN + 2 * S, 150 * MIN)).toBeNull()
    expect(run(lb, ok, 150 * MIN + S, 160 * MIN)?.r).toBe('continuous')
  })
  it('max 2 a day, 30 quiet minutes after one', () => {
    const lb = new LongBreak()
    expect(run(lb, close, 0, 10 * MIN)?.r).toBe('close_long') // 5 min
    expect(lb.active(4 * MIN)).toBe(true)
    expect(run(lb, close, 10 * MIN, 34 * MIN)).toBeNull() // quiet for 30 min
    expect(run(lb, close, 35 * MIN, 50 * MIN)?.r).toBe('close_long')
    expect(run(lb, close, 90 * MIN, 200 * MIN)).toBeNull() // 2 today
    expect(run(lb, close, 200 * MIN, 220 * MIN, 80, '2026-11-29')?.r).toBe('close_long') // new day
  })
  it('the daily count survives storage', () => {
    const lb = new LongBreak()
    lb.restore(`${DAY},2`)
    expect(run(lb, close, 0, 20 * MIN)).toBeNull()
    expect(lb.stored()).toBe(`${DAY},2`)
    expect(LONG_BREAK.seconds).toBe(300)
  })
})
