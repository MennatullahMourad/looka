import { beforeEach, describe, expect, it } from 'vitest'
import { readerProgress as rp } from './readerProgress.ts'

describe('readerProgress', () => {
  beforeEach(() => rp.clear('s'))

  it('opens on page 0 when nothing is saved', () => {
    expect(rp.page('s', 10)).toBe(0)
  })
  it('remembers the page and never goes past the last one', () => {
    rp.setPage('s', 4)
    expect(rp.page('s', 10)).toBe(4)
    expect(rp.page('s', 3)).toBe(2)
  })
  it('gives the audio second back once, only for the same page', () => {
    rp.setPage('s', 2)
    rp.setAudio('s', 2, 7.5)
    expect(rp.takeAudio('s', 3)).toBe(0)
    expect(rp.takeAudio('s', 2)).toBe(7.5)
    expect(rp.takeAudio('s', 2)).toBe(0)
  })
  it('opening the same page again keeps the audio second', () => {
    rp.setPage('s', 2)
    rp.setAudio('s', 2, 4)
    rp.setPage('s', 2)
    expect(rp.takeAudio('s', 2)).toBe(4)
    rp.setPage('s', 3)
    expect(rp.takeAudio('s', 3)).toBe(0)
  })
  it('a cleared story forgets everything, and a late audio save does nothing', () => {
    rp.setPage('s', 5)
    rp.clear('s')
    rp.setAudio('s', 5, 3)
    expect(rp.page('s', 10)).toBe(0)
    expect(rp.takeAudio('s', 5)).toBe(0)
  })
})
