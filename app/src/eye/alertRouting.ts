// Decides when an `eyeEvent` should open or close the in-app alert screen.
// Pure functions (no React, no router) so the rules are easy to test.
//
// On Android the alert over OTHER apps is a native overlay (Part A). This is the in-app
// version: web demo, iPhone Safari, and when LOOKA itself is in front.
// Open question for Part A / CONTRACT v0.2: when LOOKA is in front, who shows the alert
// (this screen or the native overlay)? Do not show both.

import type { Nudge, NudgeSignal } from './alertPolicy.ts'
import type { EyeEvent } from './types.ts'

export const TOO_CLOSE_PATH = '/alert/too-close'
export const BREAK_PATH = '/alert/break'
export const LONG_BREAK_PATH = '/alert/long-break'

/** Rest alerts: a short timed break (blink, look far away, rest the eyes). One screen per event. */
export const REST_ALERT_PATHS = {
  low_blink: '/alert/low-blink',
  long_stare: '/alert/long-stare',
  eyes_tired: '/alert/eyes-tired',
} as const

export type RestAlertKind = keyof typeof REST_ALERT_PATHS

const ALERT_PATHS: readonly string[] = [TOO_CLOSE_PATH, ...Object.values(REST_ALERT_PATHS)]

/** The two milder rest alerts: `eyes_tired` (the combined indicator) may replace them. */
const MILD_REST_PATHS: readonly string[] = [REST_ALERT_PATHS.low_blink, REST_ALERT_PATHS.long_stare]

/** Screens that an alert must not interrupt (and everything below them). */
const QUIET_PREFIXES = [
  '/', // welcome: the child has not started yet
  '/lock', // locked: nothing to interrupt
  '/welcome', // onboarding, before the setup
  '/setup', // the parent is setting the phone up
  '/privacy', // the parent reads / agrees to the privacy points
  '/calibrate', // calibration asks the child to hold the phone at a known distance
  '/parent', // the parent is using the phone, not the child
  '/dev', // developer panel
] as const

export function isQuiet(path: string): boolean {
  return QUIET_PREFIXES.some((p) => (p === '/' ? path === '/' : path === p || path.startsWith(p + '/')))
}

export type AlertNavigation =
  | { kind: 'open'; to: string; replace?: boolean } // replace: swap the alert on display, no new history entry
  | { kind: 'close' } // go back to where the child was
  | { kind: 'banner' } // low_blink (decision 2026-11-22): a small reminder for 5 s, the screen is NOT taken over
  | null

/**
 * One alert at a time: while an alert is on display a new event is ignored, with one
 * exception - `eyes_tired` (low blink rate that kept going) replaces a milder rest alert.
 *
 * @param autoOpened true when the alert screen on display was opened by an event
 *   (not by the child tapping the preview button in "More"), so only then may a
 *   `back_ok` event close it.
 */
export function alertNavigation(
  event: EyeEvent,
  currentPath: string,
  autoOpened: boolean,
): AlertNavigation {
  switch (event.type) {
    case 'too_close':
      if (ALERT_PATHS.includes(currentPath) || isQuiet(currentPath)) return null
      return { kind: 'open', to: TOO_CLOSE_PATH }
    case 'back_ok':
      return currentPath === TOO_CLOSE_PATH && autoOpened ? { kind: 'close' } : null
    case 'low_blink':
      // gentle (CONTRACT §5.10, decision 2026-11-22): a banner over the current screen, never a full alert
      if (isQuiet(currentPath) || ALERT_PATHS.includes(currentPath)) return null
      return { kind: 'banner' }
    case 'long_stare':
    case 'eyes_tired': {
      if (isQuiet(currentPath)) return null
      const to = REST_ALERT_PATHS[event.type]
      if (!ALERT_PATHS.includes(currentPath)) return { kind: 'open', to }
      return event.type === 'eyes_tired' && MILD_REST_PATHS.includes(currentPath)
        ? { kind: 'open', to, replace: true }
        : null
    }
    default:
      // eyes_closed_ok belongs to the story's own eye-break page, not to an alert screen
      return null
  }
}

/** The router `state` we attach when an event opens the alert. */
export const AUTO_OPENED_STATE = { autoOpened: true } as const

export function isAutoOpened(state: unknown): boolean {
  return typeof state === 'object' && state !== null && (state as { autoOpened?: unknown }).autoOpened === true
}

export type NudgeView =
  | { kind: 'open'; to: string; replace?: boolean }
  | { kind: 'close'; praise: boolean } // leave the full screen (praise: the child moved back)
  | { kind: 'hint'; signal: NudgeSignal } // small banner, the screen stays usable
  | null

/**
 * T5 (alert policy): what the in-app UI does with a nudge. Hints and full screens wait on quiet screens
 * (setup, parent, lock...); a break is shown everywhere except the lock and the setup.
 */
export function nudgeView(n: Nudge, currentPath: string, autoOpened: boolean): NudgeView {
  switch (n.action) {
    case 'hint':
      return isQuiet(currentPath) || currentPath === LONG_BREAK_PATH ? null : { kind: 'hint', signal: n.signal }
    case 'full':
      if (isQuiet(currentPath) || currentPath === TOO_CLOSE_PATH || currentPath === BREAK_PATH || currentPath === LONG_BREAK_PATH) return null
      return { kind: 'open', to: TOO_CLOSE_PATH, replace: ALERT_PATHS.includes(currentPath) }
    case 'close':
      return currentPath === TOO_CLOSE_PATH && autoOpened ? { kind: 'close', praise: n.praise } : null
    case 'rest': {
      if (currentPath === LONG_BREAK_PATH) return null
      // as before T5: one rest screen at a time, eyes_tired may replace a milder one
      const nav = alertNavigation({ t: 0, type: n.signal }, currentPath, autoOpened)
      return nav && nav.kind === 'open' ? nav : null
    }
    case 'break':
      if (isQuiet(currentPath) || currentPath === BREAK_PATH || currentPath === LONG_BREAK_PATH) return null
      return { kind: 'open', to: `${BREAK_PATH}?activity=${n.activity}`, replace: ALERT_PATHS.includes(currentPath) }
    case 'longBreak':
      // replaces any alert or the 2-minute break; only the quiet screens (lock, setup, parent...) keep it out
      if (isQuiet(currentPath) || currentPath === LONG_BREAK_PATH) return null
      return {
        kind: 'open',
        to: `${LONG_BREAK_PATH}?reason=${n.reason ?? ''}&seconds=${n.seconds}`,
        replace: ALERT_PATHS.includes(currentPath) || currentPath === BREAK_PATH,
      }
  }
}
