import { afterEach, describe, expect, it } from 'vitest'
import { transitionPhase } from './transition.ts'
import { nowMs, transitionStore } from './transitionStore.ts'

afterEach(() => transitionStore.stopDemo())

describe('demo clock', () => {
  it('puts the transition about 31 simulated minutes ahead and runs 30x faster', () => {
    const realNow = new Date(2026, 10, 3, 18, 20, 40).getTime()
    const at = transitionStore.startDemo('study', { realNow })
    const s = transitionStore.get()
    expect(s.schedule.studyAt).toBe('18:52') // 18:20:40 + 31 min = 18:51:40 -> next whole minute
    expect(at).toBe(new Date(2026, 10, 3, 18, 52).getTime())
    expect(nowMs(s, realNow)).toBe(at - 31 * 60_000)
    // 2 real seconds later = 1 simulated minute later
    expect(nowMs(s, realNow + 2000)).toBe(at - 30 * 60_000)
    expect(transitionPhase(nowMs(s, realNow + 2000), s.schedule)).toMatchObject({ phase: 'warn', kind: 'study' })
    // 62 real seconds later = 31 simulated minutes -> due
    expect(transitionPhase(nowMs(s, realNow + 62_000), s.schedule)).toMatchObject({ phase: 'due', at })
  })

  it('restores the real schedule and clock when the demo stops', () => {
    const before = transitionStore.get().schedule
    transitionStore.startDemo('sleep', { realNow: Date.now() })
    expect(transitionStore.get().schedule.sleepAt).not.toBe(before.sleepAt)
    transitionStore.stopDemo()
    expect(transitionStore.get().schedule).toEqual(before)
    expect(transitionStore.get().demo).toBeNull()
    expect(nowMs(transitionStore.get(), 123)).toBe(123)
  })
})
