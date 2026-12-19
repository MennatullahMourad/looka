// What the phone's Back button does (Android). Pure, so the rules are easy to test.
// Back does NOTHING on the screens the child must stay on: the lock, the transition assistant and
// the rest alerts. Anywhere else: go back when there is a screen before, else leave the app.
import { BREAK_PATH, LONG_BREAK_PATH, REST_ALERT_PATHS, TOO_CLOSE_PATH } from './alertRouting.ts'

const STAY_PATHS: readonly string[] = [
  '/lock',
  '/transition',
  TOO_CLOSE_PATH,
  BREAK_PATH,
  LONG_BREAK_PATH,
  ...Object.values(REST_ALERT_PATHS),
]

export type BackAction = 'ignore' | 'back' | 'exit'

/** @param path the router path (HashRouter: what comes after the #), not location.pathname */
export function backAction(path: string, hasHistory: boolean): BackAction {
  if (STAY_PATHS.includes(path)) return 'ignore'
  return hasHistory ? 'back' : 'exit'
}
