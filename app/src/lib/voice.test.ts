import { beforeEach, describe, expect, it, vi } from 'vitest'
import { onSpokenVoice, playVoice, stopVoice, VOICE_FILES, voiceSetting, whenVoiceEnds } from './voice.ts'

const LINES = import.meta.glob('../../../assets/voice/lines.json', { eager: true, import: 'default' })

function fakeAudio() {
  const a = { play: vi.fn(() => Promise.resolve()), pause: vi.fn(), src: '' }
  return a
}

describe('voice alerts', () => {
  beforeEach(() => {
    const m = new Map<string, string>()
    vi.stubGlobal('localStorage', { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) })
  })

  it('every clip id has a text in assets/voice/lines.json and vice versa', () => {
    const file = Object.values(LINES)[0] as { lines: Record<string, string> }
    expect(Object.keys(file.lines).sort()).toEqual([...VOICE_FILES].sort())
  })

  it('is on by default and plays the clip', () => {
    const a = fakeAudio()
    const make = vi.fn(() => a as unknown as HTMLAudioElement)
    expect(playVoice('too_close_1', make)).toBe(true)
    expect(make).toHaveBeenCalledWith(expect.stringMatching(/voice\/too_close_1\.mp3$/))
    expect(a.play).toHaveBeenCalled()
  })

  it('plays the girl clip for a girl', () => {
    const make = vi.fn(() => fakeAudio() as unknown as HTMLAudioElement)
    playVoice('rest_done_1', make, 'girl')
    expect(make).toHaveBeenCalledWith(expect.stringMatching(/voice\/rest_done_1_girl\.mp3$/))
  })

  it('stays silent when the parent switched it off, and tells the plugin', () => {
    const setVoiceAlerts = vi.fn(() => Promise.resolve())
    voiceSetting.set(false, { setVoiceAlerts })
    expect(setVoiceAlerts).toHaveBeenCalledWith({ on: false })
    const make = vi.fn()
    expect(playVoice('low_blink_1', make)).toBe(false)
    expect(make).not.toHaveBeenCalled()
    voiceSetting.set(true)
    expect(voiceSetting.get()).toBe(true)
  })

  it('a blocked play() does not throw', async () => {
    const a = { ...fakeAudio(), play: vi.fn(() => Promise.reject(new Error('NotAllowedError'))) }
    expect(playVoice('rest_done_1', () => a as unknown as HTMLAudioElement)).toBe(true)
    await Promise.resolve()
  })
})

describe('onSpokenVoice', () => {
  beforeEach(() => {
    const m = new Map<string, string>()
    vi.stubGlobal('localStorage', { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) })
  })
  it('is told when a clip starts, not when voice is off, and can unsubscribe', () => {
    const cb = vi.fn()
    const off = onSpokenVoice(cb)
    playVoice('too_close_1', () => fakeAudio() as unknown as HTMLAudioElement)
    expect(cb).toHaveBeenCalledTimes(1)
    voiceSetting.set(false)
    playVoice('too_close_1', () => fakeAudio() as unknown as HTMLAudioElement)
    expect(cb).toHaveBeenCalledTimes(1)
    voiceSetting.set(true)
    off()
    playVoice('too_close_1', () => fakeAudio() as unknown as HTMLAudioElement)
    expect(cb).toHaveBeenCalledTimes(1)
  })
})

describe('whenVoiceEnds', () => {
  function playing() {
    const l = new Map<string, () => void>()
    const a = {
      play: vi.fn(() => Promise.resolve()),
      pause: vi.fn(),
      paused: false,
      ended: false,
      addEventListener: (e: string, f: () => void) => void l.set(e, f),
      removeEventListener: (e: string) => void l.delete(e),
    }
    return { a, fire: (e: string) => l.get(e)?.(), count: () => l.size }
  }
  beforeEach(() => {
    const m = new Map<string, string>()
    vi.stubGlobal('localStorage', { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v) })
  })

  it('runs at once when nothing is playing', () => {
    stopVoice()
    const cb = vi.fn()
    whenVoiceEnds(cb)
    expect(cb).toHaveBeenCalledTimes(1)
  })
  it('waits for the clip to end, then runs once', () => {
    const p = playing()
    playVoice('too_close_1', () => p.a as unknown as HTMLAudioElement)
    const cb = vi.fn()
    whenVoiceEnds(cb)
    expect(cb).not.toHaveBeenCalled()
    p.fire('ended')
    p.fire('pause')
    expect(cb).toHaveBeenCalledTimes(1)
    expect(p.count()).toBe(0)
  })
  it('runs after the clip length + 1 s even if no end event comes (8 s when the length is unknown)', () => {
    vi.useFakeTimers()
    try {
      const p = playing()
      ;(p.a as { duration?: number }).duration = 3
      playVoice('too_close_1', () => p.a as unknown as HTMLAudioElement)
      const cb = vi.fn()
      whenVoiceEnds(cb)
      vi.advanceTimersByTime(3900)
      expect(cb).not.toHaveBeenCalled()
      vi.advanceTimersByTime(200)
      expect(cb).toHaveBeenCalledTimes(1)

      const q = playing() // no duration: unknown
      playVoice('too_close_2', () => q.a as unknown as HTMLAudioElement)
      const cb2 = vi.fn()
      whenVoiceEnds(cb2)
      vi.advanceTimersByTime(7900)
      expect(cb2).not.toHaveBeenCalled()
      vi.advanceTimersByTime(200)
      expect(cb2).toHaveBeenCalledTimes(1)
    } finally {
      vi.useRealTimers()
    }
  })
  it('can be cancelled', () => {
    const p = playing()
    playVoice('too_close_1', () => p.a as unknown as HTMLAudioElement)
    const cb = vi.fn()
    whenVoiceEnds(cb)()
    p.fire('ended')
    expect(cb).not.toHaveBeenCalled()
  })
  it('runs when the clip is stopped', () => {
    const p = playing()
    playVoice('too_close_1', () => p.a as unknown as HTMLAudioElement)
    const cb = vi.fn()
    whenVoiceEnds(cb)
    p.a.paused = true
    p.fire('pause')
    expect(cb).toHaveBeenCalledTimes(1)
  })
})
