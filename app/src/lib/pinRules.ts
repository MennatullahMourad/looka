// Parent PIN rules (Menna 2026-11-28): 6 digits; easy PINs refused; 5 wrong tries -> wait 1 minute.
// Same rules in Kotlin (eye/PinHash.kt, eye/EyePrefs.kt).
import { count, W } from './arabicCount.ts'
export const PIN_LENGTH = 6
export const MAX_TRIES = 5
export const LOCKOUT_MS = 60_000

/** All the same digit (000000, 111111), counting up or down (123456, 654321, 012345), or 2-digit repeats (121212). */
export function isWeakPin(pin: string): boolean {
  if (!/^\d+$/.test(pin)) return true
  const d = [...pin].map(Number)
  const steps = d.slice(1).map((x, i) => (x - d[i]! + 10) % 10)
  if (steps.every((s) => s === 0) || steps.every((s) => s === 1) || steps.every((s) => s === 9)) return true
  if (pin.length >= 4 && pin === pin.slice(0, 2).repeat(pin.length / 2)) return true
  return false
}

export type PinTry = { ok: boolean; lockedForMs: number }

/** Counts wrong tries; after MAX_TRIES wrong ones the PIN is refused for LOCKOUT_MS (even the right one). */
export function createPinGuard(now: () => number = Date.now) {
  let wrong = 0
  let lockedUntil = 0
  return {
    check(right: boolean): PinTry {
      const t = now()
      if (t < lockedUntil) return { ok: false, lockedForMs: lockedUntil - t }
      if (right) {
        wrong = 0
        return { ok: true, lockedForMs: 0 }
      }
      wrong += 1
      if (wrong >= MAX_TRIES) {
        wrong = 0
        lockedUntil = t + LOCKOUT_MS
        return { ok: false, lockedForMs: LOCKOUT_MS }
      }
      return { ok: false, lockedForMs: 0 }
    },
  }
}

/** «جرّبت كتير، استنى 60 ثانية» from the plugin's lockedForMs. */
export function lockoutText(ms: number): string {
  return `أرقام غلط كتير، استنى ${count(Math.ceil(ms / 1000), W.second)} وجرّب تاني`
}
