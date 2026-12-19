import { describe, expect, it } from 'vitest'
import type { EyeState } from '../eye/types.ts'
import { createTodayStats, HISTORY_DAYS, loadLevel, sanitizeHistory } from './todayStats.ts'

function mem() {
  const m = new Map<string, string>()
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) }
}

const STATE: EyeState = {
  t: 0, reliable: true, distanceCm: 40, blinkRatePerMin: 15, blinkBaselinePerMin: 15, staringSec: 2,
  posture: 'sitting', lighting: 'ok', sessionMin: 0, visualLoad: 50,
}

describe('todayStats', () => {
  it('builds the CONTRACT §4 summary from states and events', () => {
    const t = Date.parse('2026-11-21T10:00:00')
    const s = createTodayStats(() => t, mem())
    for (let i = 0; i < 125; i++) s.onState({ ...STATE, sessionMin: i / 60 })
    s.onEvent({ t, type: 'too_close', value: 25 })
    s.onEvent({ t, type: 'low_blink' })
    s.onEvent({ t, type: 'long_stare' })
    s.onEvent({ t, type: 'back_ok' }) // not counted
    s.breakDone()
    s.storyFinished()
    expect(s.get()).toEqual({
      date: '2026-11-21', screenMin: 2, eyeBreaks: { done: 1, planned: 2 }, tooCloseAlerts: 1,
      longestSessionMin: 2, visualLoad: 'medium', storiesFinished: 1,
    })
  })

  it('a lock break without a rest alert still counts as planned', () => {
    const s = createTodayStats(() => Date.parse('2026-11-21T10:00:00'), mem())
    s.breakDone()
    expect(s.get().eyeBreaks).toEqual({ done: 1, planned: 1 })
  })

  it('keeps today across restarts and starts from zero on a new day', () => {
    let t = Date.parse('2026-11-21T23:59:00')
    const storage = mem()
    const a = createTodayStats(() => t, storage)
    a.onEvent({ t, type: 'too_close' })
    const b = createTodayStats(() => t, storage)
    expect(b.get().tooCloseAlerts).toBe(1)
    t = Date.parse('2026-11-22T00:01:00')
    b.onEvent({ t, type: 'too_close' })
    expect(b.get()).toMatchObject({ date: '2026-11-22', tooCloseAlerts: 1 })
  })

  it('ignores unreliable visual load and maps levels', () => {
    const s = createTodayStats(() => Date.parse('2026-11-21T10:00:00'), mem())
    s.onState({ ...STATE, visualLoad: 80 })
    s.onState({ ...STATE, reliable: false, visualLoad: 10 })
    expect(s.get().visualLoad).toBe('high')
    expect([loadLevel(0), loadLevel(39), loadLevel(40), loadLevel(69), loadLevel(70)]).toEqual(['low', 'low', 'medium', 'medium', 'high'])
  })

  it('a finished day goes to the history (also when the app was closed over midnight)', () => {
    let t = Date.parse('2026-11-21T22:00:00')
    const storage = mem()
    const a = createTodayStats(() => t, storage)
    a.onEvent({ t, type: 'too_close' })
    t = Date.parse('2026-11-22T09:00:00')
    a.onEvent({ t, type: 'too_close' }) // rolls: the 21st is archived
    expect(a.history().map((d) => [d.date, d.tooCloseAlerts])).toEqual([['2026-11-21', 1]])
    // closed on the 22nd, opened on the 24th: the 22nd is archived at start
    t = Date.parse('2026-11-24T08:00:00')
    const b = createTodayStats(() => t, storage)
    expect(b.history().map((d) => d.date)).toEqual(['2026-11-21', '2026-11-22'])
    expect(b.get()).toMatchObject({ date: '2026-11-24', tooCloseAlerts: 0 })
  })

  it('history keeps one entry per date, oldest first, at most 14', () => {
    const days = Array.from({ length: 20 }, (_, i) => ({ date: `2026-11-${String(i + 1).padStart(2, '0')}`, screenMin: i }))
    const h = sanitizeHistory([...days, { date: '2026-11-20', screenMin: 99 }, { date: 'bad' }, null])
    expect(h).toHaveLength(HISTORY_DAYS)
    expect(h[0]!.date).toBe('2026-11-07')
    expect(h.at(-1)).toMatchObject({ date: '2026-11-20', screenMin: 99 })
  })
})
