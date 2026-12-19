import { describe, expect, it } from 'vitest'
import { isAfterSunset, resolveNight, sunTimesUtc } from './theme.ts'

describe('resolveNight', () => {
  it('day and night ignore the phone', () => {
    expect(resolveNight('day', true)).toBe(false)
    expect(resolveNight('night', false)).toBe(true)
  })
  it('auto follows sunset', () => {
    expect(resolveNight('auto', true)).toBe(true)
    expect(resolveNight('auto', false)).toBe(false)
  })
})

const hm = (m: number) => `${Math.floor(m / 60)}:${String(Math.round(m % 60)).padStart(2, '0')}`

describe('sun times for Cairo', () => {
  it('winter: sunset ~15:00 UTC (17:00 Cairo), sunrise ~04:50 UTC', () => {
    const { rise, set } = sunTimesUtc(new Date(Date.UTC(2026, 11, 21, 12)))
    expect(Math.abs(set - 15 * 60)).toBeLessThan(10)
    expect(Math.abs(rise - (4 * 60 + 49))).toBeLessThan(10)
  })
  it('summer: sunset ~17:00 UTC (8 PM Cairo summer time)', () => {
    const { set } = sunTimesUtc(new Date(Date.UTC(2026, 5, 21, 12)))
    expect(Math.abs(set - (16 * 60 + 59))).toBeLessThan(10)
    expect(hm(set)).toMatch(/^1[67]:/)
  })
  it('isAfterSunset at noon and at night', () => {
    expect(isAfterSunset(new Date(Date.UTC(2026, 10, 28, 10)))).toBe(false)
    expect(isAfterSunset(new Date(Date.UTC(2026, 10, 28, 17)))).toBe(true)
    expect(isAfterSunset(new Date(Date.UTC(2026, 10, 28, 2)))).toBe(true)
  })
})
