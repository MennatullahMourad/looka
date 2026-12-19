import { describe, expect, it } from 'vitest'
import type { DailySummary } from '../eye/types.ts'
import type { StudyClaim } from './studyClaims.ts'
import { NEUTRAL, weekDays, weekPraise, weekTips, weekTotals } from './weekReport.ts'

const day = (date: string, p: Partial<DailySummary> = {}): DailySummary => ({
  date, screenMin: 60, eyeBreaks: { done: 2, planned: 3 }, tooCloseAlerts: 1, longestSessionMin: 20, visualLoad: 'low', storiesFinished: 0, ...p,
})
const NOW = Date.parse('2026-11-29T10:00:00') // a Sunday
const boy = (b: string) => b
const girl = (_b: string, g: string) => g


describe('weekly report', () => {
  it('7 days ending today, Arabic day names, gaps are null', () => {
    const d = weekDays(NOW, [day('2026-11-23'), day('2026-11-28'), day('2026-11-10')], day('2026-11-29', { screenMin: 5 }))
    expect(d.map((x) => x.date)).toEqual(['2026-11-23', '2026-11-24', '2026-11-25', '2026-11-26', '2026-11-27', '2026-11-28', '2026-11-29'])
    expect(d[0]!.label).toBe('الاتنين')
    expect(d[6]).toMatchObject({ label: 'الحد', isToday: true })
    expect(d[1]!.summary).toBeNull()
    expect(d[6]!.summary!.screenMin).toBe(5)
  })

  it('totals: average over used days only, confirmed studies of these 7 days', () => {
    const d = weekDays(NOW, [day('2026-11-27', { screenMin: 100 }), day('2026-11-28', { screenMin: 50, longestSessionMin: 70 })], day('2026-11-29', { screenMin: 0, eyeBreaks: { done: 0, planned: 0 }, tooCloseAlerts: 0 }))
    const claims: StudyClaim[] = [
      { id: 'a', subject: 'علوم', lesson: '', at: Date.parse('2026-11-28T18:00:00'), status: 'confirmed' },
      { id: 'b', subject: 'عربي', lesson: '', at: Date.parse('2026-11-28T19:00:00'), status: 'not_yet' },
      { id: 'c', subject: 'دين', lesson: '', at: Date.parse('2026-11-01T18:00:00'), status: 'confirmed' },
    ]
    const t = weekTotals(d, claims)
    expect(t).toMatchObject({ daysUsed: 2, screenMin: 150, avgMin: 75, maxDayMin: 100, tooClose: 2, breaksDone: 4, breaksPlanned: 6, longestSessionMin: 70, studies: 1 })
  })

  it('praise first, in the child gender; tips only when something stands out, else the outdoor tip', () => {
    const d = weekDays(NOW, [day('2026-11-28', { storiesFinished: 2 })], day('2026-11-29'))
    const t = weekTotals(d, [])
    expect(weekPraise(t, girl)).toEqual(['خلّصت 4 استراحات للآخر', 'خلّصت حكايتين'])
    expect(weekTips(t, boy)).toHaveLength(1)
    expect(weekTips(t, boy)[0]).toContain('برّه')
    const heavy = weekTotals(weekDays(NOW, [day('2026-11-28', { screenMin: 200, tooCloseAlerts: 12, longestSessionMin: 95, eyeBreaks: { done: 1, planned: 6 } })], day('2026-11-29', { screenMin: 150 })), [])
    const tips = weekTips(heavy, boy)
    expect(tips).toHaveLength(3)
    expect(tips[0]).toContain('القرب')
  })

  it('an empty week has no praise and no tips', () => {
    const t = weekTotals(weekDays(NOW, [], day('2026-11-29', { screenMin: 0, eyeBreaks: { done: 0, planned: 0 }, tooCloseAlerts: 0 })), [])
    expect(weekPraise(t, boy)).toEqual([])
    expect(weekTips(t, boy)).toEqual([])
  })

  it('neutral words for the parent phone (no gender there)', () => {
    const t = weekTotals(weekDays(NOW, [day('2026-11-28', { storiesFinished: 2 })], day('2026-11-29')), [])
    expect(weekPraise(t, NEUTRAL)).toEqual(['4 استراحات خلصت للآخر', 'حكايتين خلصت'])
  })
})
