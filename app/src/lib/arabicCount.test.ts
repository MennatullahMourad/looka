import { describe, expect, it } from 'vitest'
import { count, W } from './arabicCount.ts'

describe('Egyptian Arabic counting', () => {
  it('1, 2, 3–10, 11+', () => {
    expect([1, 2, 3, 10, 11, 25, 0].map((n) => count(n, W.marra))).toEqual(['مرة واحدة', 'مرتين', '3 مرات', '10 مرات', '11 مرة', '25 مرة', '0 مرة'])
    expect(count(2, W.minute)).toBe('دقيقتين')
    expect(count(7, W.story)).toBe('7 حكايات')
    expect(count(13, W.rest)).toBe('13 استراحة')
  })
})
