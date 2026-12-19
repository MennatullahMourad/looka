import { describe, expect, it } from 'vitest'
import { AlertPolicy, POLICY } from './alertPolicy.ts'
import type { EyeEvent, EyeEventType } from './types.ts'

const ev = (type: EyeEventType): EyeEvent => ({ t: 0, type })
const S = 1000
const MIN = 60 * S

/** run ticks every second from `from` to `to` (ms) */
function ticks(p: AlertPolicy, from: number, to: number, reliable = true) {
  const out = []
  for (let t = from; t <= to; t += S) out.push(...p.tick(t, reliable))
  return out
}

describe('alert policy (T5)', () => {
  it('first too_close is a hint; moving back in time ends it quietly', () => {
    const p = new AlertPolicy()
    expect(p.onEvent(ev('too_close'), 0)).toEqual([{ action: 'hint', signal: 'too_close' }])
    expect(ticks(p, 0, 3 * S)).toEqual([])
    expect(p.onEvent(ev('back_ok'), 4 * S)).toEqual([])
    expect(ticks(p, 5 * S, 20 * S)).toEqual([])
  })

  it('still close 5 s after the hint -> full screen; moving back closes it with praise', () => {
    const p = new AlertPolicy()
    p.onEvent(ev('too_close'), 0)
    expect(ticks(p, 0, 5 * S)).toEqual([{ action: 'full', signal: 'too_close' }])
    expect(p.onEvent(ev('back_ok'), 7 * S)).toEqual([{ action: 'close', signal: 'too_close', praise: true }])
  })

  it('the full screen comes 5 s after Looka finishes her line (decision 2026-11-28)', () => {
    const p = new AlertPolicy()
    p.onEvent(ev('too_close'), 0)
    expect(ticks(p, 0, 3 * S)).toEqual([])
    p.hintLineEnded(4 * S) // her line took 4 s
    expect(ticks(p, 4 * S, 8 * S)).toEqual([]) // 5 s after 4 s is 9 s, not 5 s
    expect(ticks(p, 9 * S, 9 * S)).toEqual([{ action: 'full', signal: 'too_close' }])
    // no hint waiting (the child moved back): a late line end changes nothing
    p.onEvent(ev('back_ok'), 9 * S)
    p.hintLineEnded(20 * S)
    expect(ticks(p, 10 * S, 20 * S)).toEqual([])
    // moved back before the full screen: no full screen
    const q = new AlertPolicy()
    q.onEvent(ev('too_close'), 0)
    q.hintLineEnded(3 * S)
    expect(q.onEvent(ev('back_ok'), 6 * S)).toEqual([])
    expect(ticks(q, 7 * S, 20 * S)).toEqual([])
  })

  it('a second too_close soon after goes straight to the full screen; after 10 calm minutes a hint again', () => {
    const p = new AlertPolicy()
    p.onEvent(ev('too_close'), 0)
    p.onEvent(ev('back_ok'), 2 * S)
    expect(p.onEvent(ev('too_close'), 60 * S)).toEqual([{ action: 'full', signal: 'too_close' }])
    p.onEvent(ev('back_ok'), 62 * S)
    expect(p.onEvent(ev('too_close'), 60 * S + 10 * MIN)).toEqual([{ action: 'hint', signal: 'too_close' }])
  })

  it('ignoring the full screen for 10 s -> a 2-minute break, then a fresh start', () => {
    const p = new AlertPolicy()
    p.onEvent(ev('too_close'), 0)
    ticks(p, 0, 5 * S) // full at 5 s
    expect(ticks(p, 6 * S, 15 * S)).toEqual([{ action: 'break', activity: 0, seconds: POLICY.breakSeconds }])
    expect(p.inBreak(60 * S)).toBe(true)
    expect(p.onEvent(ev('too_close'), 60 * S)).toEqual([]) // nothing during the break
    ticks(p, 16 * S, 136 * S)
    expect(p.inBreak(136 * S)).toBe(false)
    p.onEvent(ev('back_ok'), 137 * S)
    expect(p.onEvent(ev('too_close'), 140 * S)).toEqual([{ action: 'hint', signal: 'too_close' }])
  })

  it('5 too_close in 10 minutes -> break even if the child always moves back', () => {
    const p = new AlertPolicy()
    const got = []
    for (let i = 0; i < 5; i++) {
      got.push(...p.onEvent(ev('too_close'), i * MIN))
      got.push(...p.onEvent(ev('back_ok'), i * MIN + 2 * S))
    }
    expect(got.at(-1)).toEqual({ action: 'break', activity: 0, seconds: POLICY.breakSeconds })
  })

  it('blink signals keep their alerts: low_blink banner, long_stare / eyes_tired full rest; they do not escalate', () => {
    const p = new AlertPolicy()
    expect(p.onEvent(ev('low_blink'), 0)).toEqual([{ action: 'hint', signal: 'low_blink' }])
    expect(p.onEvent(ev('long_stare'), 30 * S)).toEqual([{ action: 'rest', signal: 'long_stare' }])
    expect(p.onEvent(ev('eyes_tired'), 2 * MIN)).toEqual([{ action: 'rest', signal: 'eyes_tired' }])
    expect(ticks(p, 3 * MIN, 30 * MIN)).toEqual([])
  })

  it('no escalation while the face is not seen well; leaving the camera closes the full screen without praise', () => {
    const p = new AlertPolicy()
    p.onEvent(ev('too_close'), 0)
    expect(ticks(p, 0, 20 * S, false)).toEqual([])
    expect(ticks(p, 21 * S, 25 * S)).toEqual([{ action: 'full', signal: 'too_close' }]) // the 5 s wait resumed
    expect(ticks(p, 26 * S, 30 * S, false)).toEqual([{ action: 'close', signal: 'too_close', praise: false }])
  })
})
