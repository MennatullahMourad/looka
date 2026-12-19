import { describe, expect, it } from 'vitest'
import {
  DEFAULT_TRANSITION,
  formatHHmm12,
  minutesLeft,
  parseHHmm,
  transitionPhase,
  type Schedule,
} from './transition.ts'

const SCHEDULE: Schedule = { studyAt: '19:30', sleepAt: '21:30' }
/** Local time on a fixed day. */
const at = (h: number, m: number, s = 0) => new Date(2026, 10, 3, h, m, s).getTime()

describe('parseHHmm / formatHHmm12', () => {
  it('reads valid times and rejects bad ones', () => {
    expect(parseHHmm('19:30')).toBe(19 * 60 + 30)
    expect(parseHHmm('7:05')).toBe(7 * 60 + 5)
    expect(parseHHmm('00:00')).toBe(0)
    expect(parseHHmm('24:00')).toBeNull()
    expect(parseHHmm('7:5')).toBeNull()
    expect(parseHHmm('abc')).toBeNull()
  })

  it('shows 12-hour times like the parent page', () => {
    expect(formatHHmm12('19:30')).toBe('7:30 م')
    expect(formatHHmm12('00:15')).toBe('12:15 ص')
    expect(formatHHmm12('12:00')).toBe('12:00 م')
    expect(formatHHmm12('bad')).toBe('bad')
  })
})

describe('transitionPhase', () => {
  it('is idle long before the time', () => {
    expect(transitionPhase(at(18, 0), SCHEDULE)).toEqual({ phase: 'idle' })
  })

  it('warns from 30 minutes before (inclusive) until the last 5 minutes', () => {
    expect(transitionPhase(at(18, 59, 59), SCHEDULE).phase).toBe('idle')
    const p = transitionPhase(at(19, 0), SCHEDULE)
    expect(p).toMatchObject({ phase: 'warn', kind: 'study', at: at(19, 30), msLeft: 30 * 60_000 })
    expect(transitionPhase(at(19, 19, 59), SCHEDULE).phase).toBe('warn')
    expect(transitionPhase(at(19, 20), SCHEDULE)).toMatchObject({ phase: 'dim', level: DEFAULT_TRANSITION.minDim })
  })

  it('starts earlier when the visual load is high', () => {
    expect(transitionPhase(at(18, 50), SCHEDULE).phase).toBe('idle')
    expect(transitionPhase(at(18, 50), SCHEDULE, { highLoad: true }).phase).toBe('warn')
  })

  it('dims gradually in the last 10 minutes, visible from the start, up to maxDim', () => {
    const start = transitionPhase(at(19, 20, 1), SCHEDULE)
    const middle = transitionPhase(at(19, 25), SCHEDULE)
    const end = transitionPhase(at(19, 29, 59), SCHEDULE)
    expect(start).toMatchObject({ phase: 'dim', kind: 'study' })
    if (start.phase !== 'dim' || middle.phase !== 'dim' || end.phase !== 'dim') throw new Error('expected dim')
    expect(middle.level).toBeCloseTo((DEFAULT_TRANSITION.minDim + DEFAULT_TRANSITION.maxDim) / 2, 1)
    expect(start.level).toBeGreaterThanOrEqual(DEFAULT_TRANSITION.minDim)
    expect(start.level).toBeLessThan(DEFAULT_TRANSITION.minDim + 0.01)
    expect(end.level).toBeLessThanOrEqual(DEFAULT_TRANSITION.maxDim)
    expect(end.level).toBeGreaterThan(0.59)
  })

  it('is due at the time and stays due for lockHoldMin, then lets go', () => {
    expect(transitionPhase(at(19, 30), SCHEDULE)).toEqual({ phase: 'due', kind: 'study', at: at(19, 30) })
    expect(transitionPhase(at(20, 29), SCHEDULE).phase).toBe('due')
    // 20:30 is also 60 min before sleep at 21:30 -> idle (warn starts at 21:00)
    expect(transitionPhase(at(20, 30), SCHEDULE).phase).toBe('idle')
  })

  it('skips a transition the parent already unlocked', () => {
    const handled = new Set([at(19, 30)])
    expect(transitionPhase(at(19, 31), SCHEDULE, { handled }).phase).toBe('idle')
    // the sleep transition still comes
    expect(transitionPhase(at(21, 0), SCHEDULE, { handled })).toMatchObject({ phase: 'warn', kind: 'sleep' })
  })

  it('handles a time just after midnight (seen from the evening before)', () => {
    const late: Schedule = { studyAt: '19:30', sleepAt: '00:10' }
    const p = transitionPhase(at(23, 50), late)
    expect(p).toMatchObject({ phase: 'warn', kind: 'sleep', at: new Date(2026, 10, 4, 0, 10).getTime() })
  })

  it('prefers the most urgent transition when two overlap', () => {
    const close: Schedule = { studyAt: '19:30', sleepAt: '19:50' }
    // 19:28: study is in dim, sleep is in warn -> dim wins
    expect(transitionPhase(at(19, 28), close)).toMatchObject({ phase: 'dim', kind: 'study' })
    // 19:31: study is due -> due wins over sleep's warn
    expect(transitionPhase(at(19, 31), close)).toMatchObject({ phase: 'due', kind: 'study' })
  })

  it('ignores an invalid time instead of crashing', () => {
    expect(transitionPhase(at(19, 0), { studyAt: 'x', sleepAt: '' })).toEqual({ phase: 'idle' })
  })
})

describe('minutesLeft', () => {
  it('counts whole minutes up and never goes below 0', () => {
    expect(minutesLeft(4 * 60_000 + 10_000)).toBe(5)
    expect(minutesLeft(5 * 60_000)).toBe(5)
    expect(minutesLeft(0)).toBe(0)
    expect(minutesLeft(-3000)).toBe(0)
  })
})
