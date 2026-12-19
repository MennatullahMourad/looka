import { describe, expect, it } from 'vitest'
import {
  alertNavigation,
  AUTO_OPENED_STATE,
  isAutoOpened,
  nudgeView,
  REST_ALERT_PATHS,
  TOO_CLOSE_PATH,
} from './alertRouting.ts'
import type { EyeEvent, EyeEventType } from './types.ts'

const ev = (type: EyeEventType): EyeEvent => ({ t: 0, type })

const NORMAL_SCREENS = ['/home', '/map', '/library', '/reader/story-1', '/more', '/transition', '/reward']
const QUIET_SCREENS = ['/', '/lock', '/calibrate', '/parent', '/parent/reports', '/parent/pin', '/dev/eye']
const REST_EVENTS = ['low_blink', 'long_stare', 'eyes_tired'] as const

describe('alertNavigation: too_close', () => {
  it('opens the alert on a normal child screen', () => {
    for (const path of NORMAL_SCREENS) {
      expect(alertNavigation(ev('too_close'), path, false)).toEqual({ kind: 'open', to: TOO_CLOSE_PATH })
    }
  })

  it('does not interrupt welcome, lock, calibration, the parent area or the dev panel', () => {
    for (const path of QUIET_SCREENS) {
      expect(alertNavigation(ev('too_close'), path, false)).toBeNull()
    }
  })

  it('does not open a second alert on top of the alert', () => {
    expect(alertNavigation(ev('too_close'), TOO_CLOSE_PATH, true)).toBeNull()
  })

  it('does not interrupt a rest alert that is on display', () => {
    for (const to of Object.values(REST_ALERT_PATHS)) {
      expect(alertNavigation(ev('too_close'), to, true)).toBeNull()
    }
  })

  it('a path that only starts with a quiet word is not quiet', () => {
    expect(alertNavigation(ev('too_close'), '/parenthood', false)).toEqual({ kind: 'open', to: TOO_CLOSE_PATH })
    expect(alertNavigation(ev('too_close'), '/lockers', false)).toEqual({ kind: 'open', to: TOO_CLOSE_PATH })
  })
})

describe('alertNavigation: back_ok', () => {
  it('closes an alert that an event opened', () => {
    expect(alertNavigation(ev('back_ok'), TOO_CLOSE_PATH, true)).toEqual({ kind: 'close' })
  })

  it('leaves alone a preview the child opened from "More"', () => {
    expect(alertNavigation(ev('back_ok'), TOO_CLOSE_PATH, false)).toBeNull()
  })

  it('does nothing elsewhere', () => {
    expect(alertNavigation(ev('back_ok'), '/home', true)).toBeNull()
  })

  it('does not close a rest alert (the timer ends those)', () => {
    for (const to of Object.values(REST_ALERT_PATHS)) {
      expect(alertNavigation(ev('back_ok'), to, true)).toBeNull()
    }
  })
})

describe('alertNavigation: rest alerts (low_blink, long_stare, eyes_tired)', () => {
  it('each event opens its own screen on a normal child screen; low_blink only shows the banner', () => {
    for (const type of REST_EVENTS) {
      for (const path of NORMAL_SCREENS) {
        const want = type === 'low_blink' ? { kind: 'banner' } : { kind: 'open', to: REST_ALERT_PATHS[type] }
        expect(alertNavigation(ev(type), path, false)).toEqual(want)
      }
    }
  })

  it('never interrupts welcome, lock, calibration, the parent area or the dev panel', () => {
    for (const type of REST_EVENTS) {
      for (const path of QUIET_SCREENS) {
        expect(alertNavigation(ev(type), path, false)).toBeNull()
      }
    }
  })

  it('does not open on top of the too-close alert', () => {
    for (const type of REST_EVENTS) {
      expect(alertNavigation(ev(type), TOO_CLOSE_PATH, true)).toBeNull()
    }
  })

  it('does not open a second rest alert on top of a rest alert, except eyes_tired replacing a milder one', () => {
    const { low_blink, long_stare, eyes_tired } = REST_ALERT_PATHS
    // nothing stacks, not even the same alert twice
    expect(alertNavigation(ev('low_blink'), low_blink, true)).toBeNull()
    expect(alertNavigation(ev('long_stare'), long_stare, true)).toBeNull()
    expect(alertNavigation(ev('eyes_tired'), eyes_tired, true)).toBeNull()
    // a milder alert never replaces another one
    expect(alertNavigation(ev('low_blink'), long_stare, true)).toBeNull()
    expect(alertNavigation(ev('long_stare'), low_blink, true)).toBeNull()
    expect(alertNavigation(ev('low_blink'), eyes_tired, true)).toBeNull()
    expect(alertNavigation(ev('long_stare'), eyes_tired, true)).toBeNull()
    // the combined indicator replaces a milder alert (and does not add a history entry)
    expect(alertNavigation(ev('eyes_tired'), low_blink, true)).toEqual({ kind: 'open', to: eyes_tired, replace: true })
    expect(alertNavigation(ev('eyes_tired'), long_stare, true)).toEqual({ kind: 'open', to: eyes_tired, replace: true })
  })

  it('a normal open does not ask to replace the current history entry', () => {
    const action = alertNavigation(ev('long_stare'), '/home', false)
    expect(action).toEqual({ kind: 'open', to: REST_ALERT_PATHS.long_stare })
    expect(action).not.toHaveProperty('replace')
  })
})

describe('alertNavigation: other events', () => {
  it('eyes_closed_ok is for the story eye-break page: no alert screen', () => {
    for (const path of [...NORMAL_SCREENS, ...QUIET_SCREENS, TOO_CLOSE_PATH, ...Object.values(REST_ALERT_PATHS)]) {
      expect(alertNavigation(ev('eyes_closed_ok'), path, false)).toBeNull()
    }
  })
})

describe('isAutoOpened', () => {
  it('reads the router state we set', () => {
    expect(isAutoOpened(AUTO_OPENED_STATE)).toBe(true)
  })
  it('is false for anything else', () => {
    for (const s of [null, undefined, {}, { autoOpened: false }, { autoOpened: 'yes' }, 'autoOpened', 1]) {
      expect(isAutoOpened(s)).toBe(false)
    }
  })
})

describe('nudgeView (T5)', () => {
  it('long break opens over anything but the quiet screens, replaces the 2-min break, and blocks other alerts', () => {
    const lb = { action: 'longBreak', reason: 'continuous', seconds: 300 } as const
    expect(nudgeView(lb, '/home', false)).toEqual({ kind: 'open', to: '/alert/long-break?reason=continuous&seconds=300', replace: false })
    expect(nudgeView(lb, '/alert/break', true)).toEqual({ kind: 'open', to: '/alert/long-break?reason=continuous&seconds=300', replace: true })
    expect(nudgeView(lb, '/lock', false)).toBeNull()
    expect(nudgeView({ action: 'hint', signal: 'too_close' }, '/alert/long-break', true)).toBeNull()
    expect(nudgeView({ action: 'full', signal: 'too_close' }, '/alert/long-break', true)).toBeNull()
    expect(nudgeView({ action: 'rest', signal: 'eyes_tired' }, '/alert/long-break', true)).toBeNull()
  })
  it('opens, closes with praise only when it opened the screen, and waits on quiet screens', () => {
    expect(nudgeView({ action: 'hint', signal: 'too_close' }, '/home', false)).toEqual({ kind: 'hint', signal: 'too_close' })
    expect(nudgeView({ action: 'hint', signal: 'too_close' }, '/setup', false)).toBeNull()
    expect(nudgeView({ action: 'full', signal: 'too_close' }, '/library', false)).toEqual({ kind: 'open', to: '/alert/too-close', replace: false })
    expect(nudgeView({ action: 'close', signal: 'too_close', praise: true }, '/alert/too-close', true)).toEqual({ kind: 'close', praise: true })
    expect(nudgeView({ action: 'close', signal: 'too_close', praise: true }, '/alert/too-close', false)).toBeNull()
    expect(nudgeView({ action: 'break', activity: 2, seconds: 120 }, '/alert/too-close', true)).toEqual({ kind: 'open', to: '/alert/break?activity=2', replace: true })
    expect(nudgeView({ action: 'break', activity: 2, seconds: 120 }, '/lock', false)).toBeNull()
  })
})
