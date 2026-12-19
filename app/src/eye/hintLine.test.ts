import { beforeEach, describe, expect, it, vi } from 'vitest'
import { AlertPolicy } from './alertPolicy.ts'
import { speakHintLine } from './hintLine.ts'
import { stopVoice, voiceSetting } from '../lib/voice.ts'
import type { EyeEvent, EyeEventType } from './types.ts'

const ev = (type: EyeEventType): EyeEvent => ({ t: 0, type })
const S = 1000
const FULL = [{ action: 'full', signal: 'too_close' }]

function fakeAudio(play: () => Promise<void> = () => Promise.resolve()) {
  const target = new EventTarget()
  return Object.assign(target, { play: vi.fn(play), pause: vi.fn() })
}

/** A policy with a hint just given, its line spoken through `audio`; `clock.now` stamps the line's end. */
function setup(audio = fakeAudio()) {
  const policy = new AlertPolicy()
  const clock = { now: 0 }
  const sink = { hintLineStarted: () => policy.hintLineStarted(), hintLineEnded: vi.fn(() => policy.hintLineEnded(clock.now)) }
  policy.onEvent(ev('too_close'), 0)
  speakHintLine(sink, 'too_close_1', () => audio as unknown as HTMLAudioElement, 'boy')
  const run = (from: number, to: number) => {
    const out = []
    for (let t = from; t <= to; t += S) {
      clock.now = t
      out.push(...policy.tick(t, true))
    }
    return out
  }
  return { policy, clock, sink, audio, run }
}

describe('hint line and the full screen', () => {
  beforeEach(() => {
    const m = new Map<string, string>()
    vi.stubGlobal('localStorage', { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) })
    stopVoice()
  })

  it('audio ends normally: full screen 5 s after the end', () => {
    const { clock, audio, run, sink } = setup()
    expect(run(0, 6 * S)).toEqual([])
    clock.now = 6500
    audio.dispatchEvent(new Event('ended'))
    expect(run(7 * S, 11 * S)).toEqual([])
    expect(run(12 * S, 12 * S)).toEqual(FULL)
    expect(sink.hintLineEnded).toHaveBeenCalledTimes(1) // the next clip does not end this line again
  })

  it('audio error: counts as ended at once', () => {
    const { audio, run } = setup()
    audio.dispatchEvent(new Event('error'))
    expect(run(0, 4 * S)).toEqual([])
    expect(run(5 * S, 5 * S)).toEqual(FULL)
  })

  it('autoplay blocked: counts as ended at once, only once', async () => {
    const { run, sink } = setup(fakeAudio(() => Promise.reject(new Error('NotAllowedError'))))
    await Promise.resolve()
    await Promise.resolve()
    expect(run(0, 4 * S)).toEqual([])
    expect(run(5 * S, 5 * S)).toEqual(FULL)
    stopVoice()
    expect(sink.hintLineEnded).toHaveBeenCalledTimes(1)
  })

  it('voice switched off: counts as ended at once', () => {
    voiceSetting.set(false)
    const { run, audio } = setup()
    expect(audio.play).not.toHaveBeenCalled()
    expect(run(0, 4 * S)).toEqual([])
    expect(run(5 * S, 5 * S)).toEqual(FULL)
  })

  it('audio never ends: full screen at the 15 s cap', () => {
    const { run } = setup()
    expect(run(0, 14 * S)).toEqual([])
    expect(run(15 * S, 15 * S)).toEqual(FULL)
  })

  it('the child moves back before the line ends: no full screen', () => {
    const { policy, clock, audio, run } = setup()
    run(0, 3 * S)
    policy.onEvent(ev('back_ok'), 4 * S)
    clock.now = 6 * S
    audio.dispatchEvent(new Event('ended'))
    expect(run(5 * S, 30 * S)).toEqual([])
  })
})
