import { describe, expect, it } from 'vitest'
import { createPinGuard, isWeakPin, LOCKOUT_MS } from './pinRules.ts'

describe('pin rules', () => {
  it('refuses easy PINs', () => {
    for (const p of ['000000', '111111', '123456', '654321', '012345', '890123', '121212', '909090']) expect(isWeakPin(p)).toBe(true)
    for (const p of ['482915', '130597', '770412']) expect(isWeakPin(p)).toBe(false)
  })
  it('waits a minute after 5 wrong tries, even for the right PIN', () => {
    let t = 0
    const g = createPinGuard(() => t)
    for (let i = 0; i < 4; i++) expect(g.check(false)).toEqual({ ok: false, lockedForMs: 0 })
    expect(g.check(false)).toEqual({ ok: false, lockedForMs: LOCKOUT_MS })
    t = 30_000
    expect(g.check(true)).toEqual({ ok: false, lockedForMs: 30_000 })
    t = 60_000
    expect(g.check(true)).toEqual({ ok: true, lockedForMs: 0 })
  })
})
