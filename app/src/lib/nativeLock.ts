// The web lock page (/lock) and the native lock overlay (Kotlin) are two locks for the same transition.
// When the parent types the PIN on the native overlay while LOOKA is in the background, the web page is
// still on /lock when the child comes back. `getLockState()` (CONTRACT v0.2 draft §5.5) tells the page.
//
// Safety rule: the page leaves /lock only after it has SEEN the native lock locked during this visit,
// then unlocked. A "not locked" answer alone (native state lost after a restart, plugin without a lock)
// must never open the lock without the PIN.

export type LockCheck = 'unlocked' | 'locked' | 'unknown'

export type NativeLockState = { locked: boolean; lastUnlockMs?: number }

/**
 * Also (Menna 2026-11-24): a right PIN typed on the phone AFTER this transition began (`since`, ms) ends it,
 * even if the page never saw the native lock on — the phone itself checked the PIN.
 */
export function createNativeLockWatch(getLockState?: () => Promise<NativeLockState>, since?: number) {
  let seenLocked = false
  return {
    /** Ask the native side once. 'unlocked' = it was locked earlier in this visit and is not now. */
    async check(): Promise<LockCheck> {
      if (!getLockState) return 'unknown'
      try {
        const { locked, lastUnlockMs } = await getLockState()
        if (!locked && since !== undefined && typeof lastUnlockMs === 'number' && lastUnlockMs >= since) return 'unlocked'
        if (locked) {
          seenLocked = true
          return 'locked'
        }
        return seenLocked ? 'unlocked' : 'unknown'
      } catch {
        return 'unknown' // plugin without the method (older build, web mock)
      }
    },
  }
}
