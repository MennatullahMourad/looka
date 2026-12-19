import { describe, expect, it } from 'vitest'
import { createNativeLockWatch } from './nativeLock.ts'

/** A fake getLockState that answers from a list. */
const answers = (...locked: boolean[]) => {
  let i = 0
  return () => Promise.resolve({ locked: locked[Math.min(i++, locked.length - 1)] ?? false })
}

describe('createNativeLockWatch', () => {
  it('reports unlocked after the native lock was seen locked, then not locked (PIN on the overlay)', async () => {
    const watch = createNativeLockWatch(answers(true, false))
    expect(await watch.check()).toBe('locked') // on mount
    expect(await watch.check()).toBe('unlocked') // on resume
  })

  it('never opens the web lock when the native side was not seen locked first', async () => {
    const watch = createNativeLockWatch(answers(false, false))
    expect(await watch.check()).toBe('unknown')
    expect(await watch.check()).toBe('unknown')
  })

  it('stays locked while the native lock is on', async () => {
    const watch = createNativeLockWatch(answers(true, true))
    expect(await watch.check()).toBe('locked')
    expect(await watch.check()).toBe('locked')
  })

  it('is unknown without the method or when the call fails', async () => {
    expect(await createNativeLockWatch(undefined).check()).toBe('unknown')
    const failing = createNativeLockWatch(() => Promise.reject(new Error('not implemented')))
    expect(await failing.check()).toBe('unknown')
  })
  it('trusts a right PIN typed on the phone after this transition began (Menna 2026-11-24)', async () => {
    const at = 1_000_000
    const after = createNativeLockWatch(() => Promise.resolve({ locked: false, lastUnlockMs: at + 5_000 }), at)
    expect(await after.check()).toBe('unlocked')
    const before = createNativeLockWatch(() => Promise.resolve({ locked: false, lastUnlockMs: at - 5_000 }), at)
    expect(await before.check()).toBe('unknown') // an older PIN (yesterday's lock) does not count
    const noSince = createNativeLockWatch(() => Promise.resolve({ locked: false, lastUnlockMs: at + 5_000 }))
    expect(await noSince.check()).toBe('unknown')
  })
})
