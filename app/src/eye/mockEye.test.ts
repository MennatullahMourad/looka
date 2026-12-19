import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { createMockEye } from './mockEye.ts'
import type { EyeEvent, EyeState } from './types.ts'

describe('createMockEye (LookaEye plugin mock)', () => {
  beforeEach(() => {
    vi.useFakeTimers()
  })
  afterEach(() => {
    vi.useRealTimers()
  })

  it('emits eyeState about once per second after start() and stops after stop()', async () => {
    const eye = createMockEye({ seed: 1 })
    const states: EyeState[] = []
    await eye.addListener('eyeState', (s) => states.push(s))
    await eye.start()
    vi.advanceTimersByTime(3000)
    expect(states).toHaveLength(3)
    await eye.stop()
    vi.advanceTimersByTime(3000)
    expect(states).toHaveLength(3)
  })

  it('removing a listener stops delivery to it', async () => {
    const eye = createMockEye({ seed: 1 })
    const got: EyeState[] = []
    const handle = await eye.addListener('eyeState', (s) => got.push(s))
    await eye.start()
    vi.advanceTimersByTime(2000)
    await handle.remove()
    vi.advanceTimersByTime(2000)
    expect(got).toHaveLength(2)
    await eye.stop()
  })

  it('the same function registered twice stays two registrations (React StrictMode)', async () => {
    // Regression: useEyeState registers `setState` (a stable function), StrictMode mounts,
    // unmounts and mounts again. Removing the first registration must not drop the second.
    const eye = createMockEye({ seed: 1 })
    const got: EyeState[] = []
    const listener = (s: EyeState) => got.push(s)
    const first = await eye.addListener('eyeState', listener)
    await eye.addListener('eyeState', listener)
    await first.remove()
    await eye.start()
    vi.advanceTimersByTime(2000)
    expect(got).toHaveLength(2)
    await eye.stop()
  })

  it('delivers eyeEvent when the scenario calls for it', async () => {
    const eye = createMockEye({ seed: 1 })
    const events: EyeEvent[] = []
    await eye.addListener('eyeEvent', (e) => events.push(e))
    eye.setScenario('too_close')
    await eye.start()
    vi.advanceTimersByTime(5000)
    expect(events.map((e) => e.type)).toEqual(['too_close'])
    await eye.stop()
  })

  it('unlock checks the PIN locally and never records it', async () => {
    const eye = createMockEye()
    await eye.setPin({ pin: '482915' })
    expect(await eye.unlock({ pin: '000000' })).toEqual({ unlocked: false, lockedForMs: 0 })
    expect(await eye.unlock({ pin: '482915' })).toEqual({ unlocked: true, lockedForMs: 0 })
    expect(JSON.stringify(eye.calls)).not.toContain('482915')
    expect(JSON.stringify(eye.calls)).not.toContain('000000')
  })

  it('records the commands the UI sent', async () => {
    const eye = createMockEye()
    await eye.setSchedule({ studyAt: '17:00', sleepAt: '21:30' })
    await eye.calibrate({ knownDistanceCm: 30 })
    expect(eye.calls.map((c) => c.method)).toEqual(['setSchedule', 'calibrate'])
  })

  it('records clearCalibration without arguments', async () => {
    const eye = createMockEye()
    await eye.clearCalibration?.()
    expect(eye.calls.map((c) => c.method)).toEqual(['clearCalibration'])
    expect(eye.calls[0]?.args).toBeUndefined()
  })
})
