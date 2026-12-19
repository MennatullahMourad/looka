// «وضع العرض» (Menna 2026-11-28): for showing LOOKA (e.g. to the doctor). The real numbers stay on screen
// (2:00 is really 2 minutes); an ✕ lets the presenter close a rest / break early. Off by default; saved here.
import { useSyncExternalStore } from 'react'

const KEY = 'looka.demoMode.v1'
let on = (() => {
  try {
    return typeof localStorage !== 'undefined' && localStorage.getItem(KEY) === '1'
  } catch {
    return false
  }
})()
const listeners = new Set<() => void>()

export const demoMode = {
  get: () => on,
  set(v: boolean) {
    on = v
    try {
      localStorage.setItem(KEY, v ? '1' : '0')
    } catch {
      // storage blocked: this session only
    }
    listeners.forEach((l) => l())
  },
  subscribe(l: () => void) {
    listeners.add(l)
    return () => {
      listeners.delete(l)
    }
  },
}

export function useDemoMode(): boolean {
  return useSyncExternalStore(demoMode.subscribe, demoMode.get)
}
