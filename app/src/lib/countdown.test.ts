import { describe, expect, it } from 'vitest'
import { formatClock, remainingSec, ringDegrees } from './countdown.ts'

describe('remainingSec', () => {
  it('is the full time at the start', () => {
    expect(remainingSec(1000, 1000, 20)).toBe(20)
  })

  it('counts whole seconds up: a part of a second still counts as one', () => {
    expect(remainingSec(0, 1, 20)).toBe(20) // 19.999 s left
    expect(remainingSec(0, 999, 20)).toBe(20) // 19.001 s left
    expect(remainingSec(0, 1000, 20)).toBe(19) // exactly 19 s left
    expect(remainingSec(0, 1001, 20)).toBe(19) // 18.999 s left
    expect(remainingSec(0, 19_999, 20)).toBe(1)
  })

  it('is 0 at the end and stays 0 after it', () => {
    expect(remainingSec(0, 20_000, 20)).toBe(0)
    expect(remainingSec(0, 5_000_000, 20)).toBe(0)
  })

  it('shows the true time after a long pause (throttled tab, sleeping phone)', () => {
    expect(remainingSec(0, 45_000, 60)).toBe(15)
  })

  it('never shows more than the total when the clock goes backwards', () => {
    expect(remainingSec(10_000, 4_000, 20)).toBe(20)
  })
})

describe('ringDegrees', () => {
  it('is a full ring at the start, half at half time, empty at the end', () => {
    expect(ringDegrees(20, 20)).toBe(360)
    expect(ringDegrees(10, 20)).toBe(180)
    expect(ringDegrees(0, 20)).toBe(0)
  })

  it('is clamped to 0..360 and safe for a zero total', () => {
    expect(ringDegrees(30, 20)).toBe(360)
    expect(ringDegrees(-3, 20)).toBe(0)
    expect(ringDegrees(5, 0)).toBe(0)
  })
})

describe('formatClock', () => {
  it('shows minutes and two-digit seconds', () => {
    expect(formatClock(45)).toBe('0:45')
    expect(formatClock(72)).toBe('1:12')
    expect(formatClock(120)).toBe('2:00')
    expect(formatClock(600)).toBe('10:00')
  })

  it('never shows a negative time', () => {
    expect(formatClock(0)).toBe('0:00')
    expect(formatClock(-4)).toBe('0:00')
  })
})
