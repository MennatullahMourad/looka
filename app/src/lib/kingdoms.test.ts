import { describe, expect, it } from 'vitest'
import {
  KINGDOMS,
  STAR_RULES,
  checkTerm,
  createStarsStore,
  earn,
  initialStars,
  nextTermEnd,
  sanitizeStars,
  starsIn,
  starsToNextStation,
  stationsReached,
} from './kingdoms.ts'

function mem() {
  const m = new Map<string, string>()
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) }
}
const NOV = new Date(2026, 10, 21, 10).getTime()

describe('kingdom pictures', () => {
  it('every station has a platform on the picture', () => {
    for (const k of KINGDOMS) {
      expect(k.stops).toHaveLength(k.stations.length)
      for (const p of k.stops) expect(p.x > 0 && p.x < 856 && p.y > 0 && p.y < 1837).toBe(true)
    }
  })
})

describe('terms', () => {
  it('ends the term on 20 Jan or 15 Jun, whichever comes next', () => {
    expect(new Date(nextTermEnd(NOV)).toDateString()).toBe(new Date(2027, 0, 20).toDateString())
    expect(new Date(nextTermEnd(new Date(2027, 1, 1).getTime())).toDateString()).toBe(new Date(2027, 5, 15).toDateString())
    expect(new Date(nextTermEnd(new Date(2027, 6, 1).getTime())).toDateString()).toBe(new Date(2028, 0, 20).toDateString())
  })
})

describe('stars', () => {
  it('pays each thing once, by the agreed sources only', () => {
    let s = initialStars(NOV)
    s = earn(s, 'storyQuestion', 'night:1')
    s = earn(s, 'storyQuestion', 'night:1') // same question again
    s = earn(s, 'transitionDone', 'study:123')
    s = earn(s, 'parentConfirmedStudy', '2026-11-21:x')
    expect(starsIn(s)).toBe(STAR_RULES.storyQuestion + STAR_RULES.transitionDone + STAR_RULES.parentConfirmedStudy)
    expect(Object.keys(STAR_RULES)).not.toContain('restAlert')
  })

  it('reaches stations along the way to the castle', () => {
    const k = KINGDOMS[0]!
    expect(stationsReached(0, k)).toBe(1)
    expect(starsToNextStation(0, k)).toBe(12)
    expect(stationsReached(12, k)).toBe(2)
    expect(stationsReached(59, k)).toBe(5)
    expect(stationsReached(60, k)).toBe(6)
    expect(starsToNextStation(60, k)).toBeNull()
  })
})

describe('kingdom opening', () => {
  it('needs BOTH the end of the term and the target', () => {
    let s = initialStars(NOV)
    s = { ...s, stars: { sky: 60 } }
    expect(checkTerm(s, NOV).kingdom).toBe(0) // target reached, term not over
    const after = checkTerm(s, s.termEndsAt)
    expect(after.kingdom).toBe(1)
    expect(after.justOpened).toBe(1)
    expect(after.termEndsAt).toBeGreaterThan(s.termEndsAt)

    const few = checkTerm({ ...initialStars(NOV), stars: { sky: 59 } }, nextTermEnd(NOV))
    expect(few.kingdom).toBe(0) // term over, target missed: same kingdom, next term
    expect(starsIn(few)).toBe(59)
  })

  it('the last kingdom stays open', () => {
    const s = { ...initialStars(NOV), kingdom: KINGDOMS.length - 1, stars: { sunset: 999 } }
    expect(checkTerm(s, s.termEndsAt).kingdom).toBe(KINGDOMS.length - 1)
  })

  it('demo: +stars and "term ended now" open the next kingdom; the state survives a restart', () => {
    const storage = mem()
    const store = createStarsStore(() => NOV, storage)
    for (let i = 0; i < 6; i++) store.demoAddStars(10)
    store.demoEndTerm()
    expect(store.get().kingdom).toBe(1)
    expect(store.get().justOpened).toBe(1)
    store.seenOpening()
    const again = createStarsStore(() => NOV, storage)
    expect(again.get().kingdom).toBe(1)
    expect(again.get().justOpened).toBeNull()
    expect(starsIn(again.get(), 0)).toBe(60)
  })

  it('drops broken stored data', () => {
    const s = sanitizeStars({ kingdom: 9, stars: { sky: -3, other: 5 }, paid: [1, 'a'], justOpened: 0 }, NOV)
    expect(s.kingdom).toBe(0)
    expect(s.stars).toEqual({})
    expect(s.paid).toEqual(['a'])
    expect(s.justOpened).toBeNull()
  })
})
