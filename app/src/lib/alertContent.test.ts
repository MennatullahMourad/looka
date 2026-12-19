import { describe, expect, it } from 'vitest'
import { REST_ALERT_PATHS } from '../eye/alertRouting.ts'
import { REST_CONTENT } from './alertContent.ts'

describe('rest alert content', () => {
  const kinds = Object.keys(REST_ALERT_PATHS)

  it('every rest alert has content and every content belongs to a rest alert', () => {
    expect(Object.keys(REST_CONTENT).sort()).toEqual([...kinds].sort())
  })

  it('has a title, a body and a timer of 5 s to 2 min for each', () => {
    for (const kind of kinds) {
      const c = REST_CONTENT[kind as keyof typeof REST_CONTENT]
      for (const t of [c.title.boy, c.title.girl, c.body.boy, c.body.girl]) expect(t.trim().length).toBeGreaterThan(0)
      expect(c.seconds).toBeGreaterThanOrEqual(5)
      expect(c.seconds).toBeLessThanOrEqual(120)
    }
  })

  it('the combined "eyes tired" alert is the longest rest', () => {
    const { low_blink, long_stare, eyes_tired } = REST_CONTENT
    expect(eyes_tired.seconds).toBeGreaterThan(long_stare.seconds)
    expect(eyes_tired.seconds).toBeGreaterThan(low_blink.seconds)
  })

  it('the alert paths are distinct and under /alert/', () => {
    const paths = Object.values(REST_ALERT_PATHS)
    expect(new Set(paths).size).toBe(paths.length)
    for (const p of paths) expect(p.startsWith('/alert/')).toBe(true)
  })
})
