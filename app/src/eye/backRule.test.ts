import { describe, expect, it } from 'vitest'
import { backAction } from './backRule.ts'

describe('backAction', () => {
  it.each([
    '/lock',
    '/transition',
    '/alert/too-close',
    '/alert/break',
    '/alert/long-break',
    '/alert/low-blink',
    '/alert/long-stare',
    '/alert/eyes-tired',
  ])('does nothing on %s, with or without history', (p) => {
    expect(backAction(p, true)).toBe('ignore')
    expect(backAction(p, false)).toBe('ignore')
  })
  it('goes back when there is history', () => {
    expect(backAction('/library', true)).toBe('back')
    expect(backAction('/home', true)).toBe('back')
  })
  it('leaves the app when there is no history', () => {
    expect(backAction('/home', false)).toBe('exit')
  })
})
