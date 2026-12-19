// State of the transition assistant shared by the gate, the transition screen, the lock and the
// parent page: the schedule, the transitions already unlocked, and the demo clock.
// The schedule is saved with the profile on the child's phone (lib/profile.ts) and sent to the
// native plugin (`setSchedule`); later it also comes from the parent through Firebase (CONTRACT §4).
// The demo changes it only in memory and puts it back when the demo ends.
import { useSyncExternalStore } from 'react'
import { profileStore } from './profile.ts'
import type { Schedule } from './transition.ts'

/**
 * Demo clock: time runs `speed` times faster from `fakeStart`, so a 30-minute transition can be
 * shown in about a minute. Only for the demo / design review; clearly labelled on screen.
 */
export type DemoClock = { realStart: number; fakeStart: number; speed: number; savedSchedule: Schedule }

export type TransitionStore = {
  schedule: Schedule
  handled: ReadonlySet<number> // transition times (ms) the parent unlocked
  demo: DemoClock | null
}

let state: TransitionStore = {
  schedule: profileStore.get().schedule,
  handled: new Set(),
  demo: null,
}
const listeners = new Set<() => void>()

function set(next: Partial<TransitionStore>) {
  state = { ...state, ...next }
  listeners.forEach((l) => l())
}

export const transitionStore = {
  get: () => state,
  subscribe(listener: () => void) {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  },
  /** The parent's new times: saved on the phone (not during a demo). */
  setSchedule(schedule: Schedule) {
    if (state.demo) set({ demo: { ...state.demo, savedSchedule: schedule } })
    else set({ schedule })
    profileStore.update({ schedule })
  },
  markHandled(at: number) {
    set({ handled: new Set([...state.handled, at]) })
  },
  /**
   * Start the demo: `kind`'s time is set to the next whole minute after `leadMin` simulated
   * minutes, and the clock runs `speed` times faster. Returns the transition time (ms).
   */
  startDemo(kind: 'study' | 'sleep', options: { leadMin?: number; speed?: number; realNow?: number } = {}) {
    const leadMin = options.leadMin ?? 31
    const speed = options.speed ?? 30
    const realNow = options.realNow ?? Date.now()
    const target = new Date(realNow + leadMin * 60_000)
    target.setSeconds(0, 0)
    target.setMinutes(target.getMinutes() + 1) // next whole minute (a schedule has no seconds)
    const at = target.getTime()
    const time = `${String(target.getHours()).padStart(2, '0')}:${String(target.getMinutes()).padStart(2, '0')}`
    set({
      schedule: { ...state.schedule, [kind === 'study' ? 'studyAt' : 'sleepAt']: time },
      demo: { realStart: realNow, fakeStart: at - leadMin * 60_000, speed, savedSchedule: state.demo?.savedSchedule ?? state.schedule },
    })
    return at
  },
  /** End the demo: real clock again, and the schedule from before the demo. */
  stopDemo() {
    if (state.demo) set({ schedule: state.demo.savedSchedule, demo: null })
  },
}

/** Current time (ms): the real clock, or the demo clock while a demo runs. */
export function nowMs(store: TransitionStore = state, realNow: number = Date.now()): number {
  const d = store.demo
  return d ? d.fakeStart + (realNow - d.realStart) * d.speed : realNow
}

export function useTransitionStore(): TransitionStore {
  return useSyncExternalStore(transitionStore.subscribe, transitionStore.get)
}
