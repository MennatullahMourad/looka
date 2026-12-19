// Spoken alerts (decision 2026-11-21): a 6-year-old may not read the alert, so Looka also SAYS it.
// Clips: assets/voice/<id>.mp3, texts in assets/voice/lines.json (made by stories/tools/make_audio_gemini.py).
// The parent can switch it off (parent settings); the choice is stored on this phone and sent to the
// native plugin (`setVoiceAlerts`, CONTRACT v0.2 draft §5.6) so the overlays over other apps follow it.
// Web note: a WebView may refuse to start audio that no tap started; then nothing is heard and nothing
// breaks (the text is still on screen). Over other apps the native overlay plays the clip (Kotlin).
import { useSyncExternalStore } from 'react'
import { asset } from './asset.ts'
import { profileStore } from './profile.ts'
import { clipFor, LINES } from './alertLines.ts'

/** Every clip id in assets/voice/lines.json (variants _1.._4, stages soon_*_30/15/10/5; `_girl` = girl version). */
export const VOICE_FILES: readonly string[] = Object.keys(LINES)

const KEY = 'looka.voice.v1'
const listeners = new Set<() => void>()

function read(): boolean {
  try {
    return localStorage.getItem(KEY) !== 'off' // default ON
  } catch {
    return true
  }
}

export const voiceSetting = {
  get: read,
  set(on: boolean, plugin?: { setVoiceAlerts?: (o: { on: boolean }) => Promise<void> }) {
    try {
      localStorage.setItem(KEY, on ? 'on' : 'off')
    } catch {
      /* storage blocked: the setting lasts for this visit only */
    }
    listeners.forEach((l) => l())
    if (plugin?.setVoiceAlerts) void plugin.setVoiceAlerts({ on }).catch(() => {})
  },
  subscribe(l: () => void) {
    listeners.add(l)
    return () => listeners.delete(l)
  },
}

export function useVoiceSetting(): boolean {
  return useSyncExternalStore(voiceSetting.subscribe, read, () => true)
}

let current: HTMLAudioElement | null = null
const spokenListeners = new Set<() => void>()

/**
 * Runs `cb` each time Looka starts to SPEAK an alert / hint / reminder here (playVoice with voice on).
 * The story reader uses it to pause its own narration so the two voices do not overlap. The narration
 * is not played with playVoice, so it never triggers this by itself.
 */
export function onSpokenVoice(cb: () => void): () => void {
  spokenListeners.add(cb)
  return () => void spokenListeners.delete(cb)
}
let currentEnd: (() => void) | null = null

/** Ends the playing clip's `onEnd` (once). */
function endCurrent(): void {
  const cb = currentEnd
  currentEnd = null
  cb?.()
}

/**
 * Plays Looka's clip `id` (e.g. 'too_close_2'; the girl version for a girl when there is one) if spoken alerts are on.
 * Missing file / blocked autoplay → silent. `onEnd` runs once when the clip ends, fails, is stopped or replaced, or
 * at once when voice is off (as VoicePlayer.play in Kotlin).
 */
export function playVoice(
  id: string,
  make: (src: string) => HTMLAudioElement = (src) => new Audio(src),
  gender: '' | 'boy' | 'girl' = profileStore.get().gender,
  onEnd?: () => void,
): boolean {
  if (!read()) {
    onEnd?.()
    return false
  }
  try {
    stopVoice()
    spokenListeners.forEach((l) => l())
    const a = make(asset(`voice/${clipFor(id, gender === 'girl')}.mp3`))
    current = a
    currentEnd = onEnd ?? null
    const done = () => {
      if (current === a) endCurrent() // a replaced clip was ended by stopVoice already
    }
    if (onEnd) {
      a.addEventListener('ended', done)
      a.addEventListener('error', done)
    }
    void a.play().catch(done)
    return true
  } catch {
    if (currentEnd) endCurrent()
    else onEnd?.()
    return false
  }
}

/**
 * Runs `cb` once when the clip playing now ends, fails or is stopped; at once when none is playing
 * (voice off, blocked autoplay, missing file). Returns a function that cancels the wait.
 * Used by the too_close alert: it closes after its spoken sentence, not in the middle of it.
 * Safety: `cb` also runs after the clip's length + 1 s (8 s when the length is unknown), so a clip that
 * never reports its end cannot keep the alert open.
 */
export function whenVoiceEnds(cb: () => void): () => void {
  const a = current
  if (!a || a.paused || a.ended) {
    cb()
    return () => {}
  }
  const events = ['ended', 'error', 'pause'] as const
  let done = false
  const known = Number.isFinite(a.duration) && a.duration > 0
  const timer = setTimeout(() => fire(), (known ? a.duration : 7) * 1000 + 1000)
  const off = () => {
    clearTimeout(timer)
    events.forEach((e) => a.removeEventListener(e, fire))
  }
  function fire() {
    if (done) return
    done = true
    off()
    cb()
  }
  events.forEach((e) => a.addEventListener(e, fire))
  return () => {
    done = true
    off()
  }
}

export function stopVoice(): void {
  current?.pause()
  current = null
  endCurrent()
}
