import { describe, expect, it } from 'vitest'
import { clipFor, LINES, lineFor, pickVariant, screenText, STAGES, stageId, variantsOf } from './alertLines.ts'
import { reminderStage } from './transition.ts'

describe('alert lines (Menna 2026-11-23)', () => {
  it('has 4 variants for the repeating alerts and one line per stage', () => {
    for (const f of ['too_close', 'low_blink', 'long_stare', 'eyes_tired', 'rest_done', 'break_sleep', 'lock_study', 'lock_sleep'] as const)
      expect(variantsOf(f)).toEqual([1, 2, 3, 4].map((n) => `${f}_${n}`))
    expect(variantsOf('break_study')).toEqual(['break_study'])
    for (const k of ['study', 'sleep'] as const) for (const s of STAGES) expect(LINES[stageId(k, s)]).toBeTruthy()
  })
  it('never picks the same variant twice in a row', () => {
    let prev = ''
    for (let i = 0; i < 40; i++) {
      const id = pickVariant('low_blink', () => (i * 0.37) % 1)
      expect(id).not.toBe(prev)
      prev = id
    }
  })
  it('girl file only when there is one; the screen text has no audio-only vowels', () => {
    expect(clipFor('too_close_1', true)).toBe('too_close_1_girl')
    expect(clipFor('rest_done_2', true)).toBe('rest_done_2') // same words for both
    expect(lineFor('too_close_2', true)).toContain('منّك') // «مِنِّك» on screen without the kasras
    expect(screenText('عِينِك')).toBe('عينك')
    for (const id of Object.keys(LINES)) expect(lineFor(id.replace(/_girl$/, ''), id.endsWith('_girl'))).not.toMatch(/[ً-ِْ]/)
    expect(lineFor('lock_study_1', false)).not.toContain('الرقم السري')
  })
  it('reminder stages: 30 / 15 / 10 / 5 minutes before', () => {
    const m = 60_000
    expect(reminderStage(31 * m)).toBeNull()
    expect(reminderStage(30 * m)).toBe(30)
    expect(reminderStage(20 * m)).toBe(30)
    expect(reminderStage(12 * m)).toBe(15)
    expect(reminderStage(10 * m)).toBe(10)
    expect(reminderStage(4 * m)).toBe(5)
    expect(reminderStage(0)).toBeNull()
  })
})
