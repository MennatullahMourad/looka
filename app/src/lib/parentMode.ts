// How long parent mode stays open after the PIN (components/ParentGate.tsx). In memory only.
const OPEN_FOR_MS = 10 * 60_000 // mock value
let openUntil = 0

export const parentMode = {
  isOpen: (now = Date.now()) => now < openUntil,
  open: (now = Date.now()) => {
    openUntil = now + OPEN_FOR_MS
  },
  close: () => {
    openUntil = 0
  },
}

/** The child's own screens: opening one closes parent mode (components/ParentModeWatcher.tsx). */
const CHILD_SCREENS = ['/home', '/library', '/map', '/more', '/play', '/reader', '/audio', '/welcome']

export function isChildScreen(path: string): boolean {
  return CHILD_SCREENS.some((p) => path === p || path.startsWith(p + '/'))
}
