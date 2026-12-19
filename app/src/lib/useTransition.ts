import { useEffect, useState } from 'react'
import { mockEye } from '../eye/client.ts'
import { useEyeState } from '../eye/useEye.ts'
import { transitionPhase, type TransitionPhase } from './transition.ts'
import { useProfile } from './profile.ts'
import { nowMs, useTransitionStore, type TransitionStore } from './transitionStore.ts'

/** Visual load (0-100, from `eyeState`) at or above which the reminder starts earlier. Mock value. */
export const HIGH_LOAD = 70

/** The current transition phase, recomputed every `tickMs` (and on store changes). */
export function useTransition(tickMs = 500): { phase: TransitionPhase; store: TransitionStore; now: number } {
  const store = useTransitionStore()
  const { studyOn, sleepOn } = useProfile()
  const eyeState = useEyeState()
  const [realNow, setRealNow] = useState(() => Date.now())
  useEffect(() => {
    const id = setInterval(() => setRealNow(Date.now()), tickMs)
    return () => clearInterval(id)
  }, [tickMs])

  const now = nowMs(store, realNow)
  // CONTRACT: no judgement from unreliable readings -> only a reliable high load starts earlier.
  const highLoad = eyeState?.reliable === true && eyeState.visualLoad >= HIGH_LOAD
  // a transition the parent turned off is skipped (an empty time is ignored by transitionPhase);
  // the demo always runs. On the web preview (mock eye) the clock-based transitions are off
  // (Menna 2026-11-23): they interrupted story testing; the web shows a transition only from the
  // parent's demo buttons. The phone keeps the real schedule.
  const clockOn = mockEye === null
  const schedule = store.demo
    ? store.schedule
    : {
        studyAt: clockOn && studyOn ? store.schedule.studyAt : '',
        sleepAt: clockOn && sleepOn ? store.schedule.sleepAt : '',
      }
  const phase = transitionPhase(now, schedule, { highLoad, handled: store.handled })
  return { phase, store, now }
}

export const KIND_TEXT = {
  study: { name: 'المذاكرة', soon: 'فاضل شوية ونبدأ المذاكرة', due: 'وقت المذاكرة جه!' },
  sleep: { name: 'النوم', soon: 'فاضل شوية وننام', due: 'وقت النوم جه!' },
} as const
