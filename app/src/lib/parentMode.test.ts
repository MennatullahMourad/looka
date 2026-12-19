import { describe, expect, it } from 'vitest'
import { isChildScreen } from './parentMode.ts'

describe('parent mode closes on the child screens', () => {
  it('knows which screens are the child’s', () => {
    for (const p of ['/home', '/library', '/map', '/reader/dadd-moon', '/audio/looka-origin', '/more']) expect(isChildScreen(p)).toBe(true)
    for (const p of ['/parent', '/parent/settings', '/calibrate', '/alert/too-close', '/transition', '/reward', '/credits']) expect(isChildScreen(p)).toBe(false)
  })
})
