import { describe, expect, it } from 'vitest'
import { PRIVACY_POINTS, privacy } from './privacy.ts'

describe('privacy consent', () => {
  it('starts not accepted; accept() remembers it and the time (storage may be missing)', () => {
    expect(privacy.accepted()).toBe(false)
    privacy.accept(1234)
    expect(privacy.accepted()).toBe(true)
    expect(privacy.acceptedAt()).toBe(1234)
  })
  it('claims no encryption the app does not have; the medical line stays only in «المزيد»', () => {
    expect(PRIVACY_POINTS.some((p) => p.title.includes('طبي'))).toBe(false)
    expect(PRIVACY_POINTS.map((p) => p.text).join(' ')).not.toMatch(/مشفّر|تشفير|encrypt/)
  })
})
