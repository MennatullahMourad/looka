import { useEffect, useRef, useState } from 'react'
import { eye } from './client.ts'
import type { Nudge } from './alertPolicy.ts'
import type { EyeEvent, EyeState } from './types.ts'

/** Latest `eyeState` (about once per second), or null before the first one. */
export function useEyeState(): EyeState | null {
  const [state, setState] = useState<EyeState | null>(null)
  useEffect(() => {
    const handle = eye.addListener('eyeState', setState)
    return () => {
      void handle.then((h) => h.remove())
    }
  }, [])
  return state
}

/** Call `onEvent` for every `eyeEvent` (too_close, low_blink, ...). */
export function useEyeEvents(onEvent: (event: EyeEvent) => void): void {
  const latest = useRef(onEvent)
  useEffect(() => {
    latest.current = onEvent
  })
  useEffect(() => {
    const handle = eye.addListener('eyeEvent', (e) => latest.current(e))
    return () => {
      void handle.then((h) => h.remove())
    }
  }, [])
}

/** Call `onNudge` for every `eyeNudge` (hint / full / close / break, eye/alertPolicy.ts). */
export function useEyeNudges(onNudge: (nudge: Nudge) => void): void {
  const latest = useRef(onNudge)
  useEffect(() => {
    latest.current = onNudge
  })
  useEffect(() => {
    const handle = eye.addListener('eyeNudge', (n) => latest.current(n))
    return () => {
      void handle.then((h) => h.remove())
    }
  }, [])
}

/** Looka's eye battery 0-100 from the latest EyeState, or null when the eye service does not send it. */
export function useEyeBattery(): number | null {
  const s = useEyeState()
  return typeof s?.eyeBattery === 'number' ? s.eyeBattery : null
}
