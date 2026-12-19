import { describe, expect, it } from 'vitest'
import { confidenceOf, isCalibrated, makeReceipt, receiptText } from './confidence.ts'
import type { EyeState } from './types.ts'

const s: EyeState = {
  t: 0, reliable: true, distanceCm: 24, blinkRatePerMin: 6, blinkBaselinePerMin: 15, staringSec: 12,
  posture: 'sitting', lighting: 'ok', sessionMin: 10, visualLoad: 20,
}

describe('confidence (CONTRACT §5.1–5.2)', () => {
  it('works it out from the v0.1 fields when the plugin does not send it', () => {
    expect(confidenceOf(null, true)).toBe('monitoring_blocked')
    expect(confidenceOf({ ...s, reliable: false, reason: 'no_face', distanceCm: null }, true)).toBe('not_visible')
    expect(confidenceOf(s, false)).toBe('not_sure') // adult 1.17 cm iris, not calibrated
    expect(confidenceOf(s, true)).toBe('confident')
  })
  it("the plugin's own values win", () => {
    expect(confidenceOf({ ...s, confidence: 'not_sure' }, true)).toBe('not_sure')
    expect(isCalibrated({ distanceCalibrated: true }, false)).toBe(true)
    expect(isCalibrated({ distanceCalibrated: false }, true)).toBe(false)
    expect(isCalibrated(null, true)).toBe(true)
  })
})

describe('alert receipts', () => {
  it('too_close carries the distance and says when it is not calibrated', () => {
    const r = makeReceipt({ t: 1, type: 'too_close', value: 22.4 }, s, false)!
    expect(r).toMatchObject({ type: 'too_close', distanceCm: 22.4, calibrated: false, confidence: 'not_sure' })
    expect(receiptText(r)).toEqual({ title: 'قريب من الشاشة', evidence: '22 سم · المسافة مش متعايرة' })
    expect(receiptText(makeReceipt({ t: 1, type: 'too_close', value: 22 }, s, true)!).evidence).toBe('22 سم')
  })
  it('low_blink compares with the child’s own normal; long_stare gives the seconds', () => {
    expect(receiptText(makeReceipt({ t: 1, type: 'low_blink' }, s, true)!).evidence).toBe('6 رمشات في الدقيقة (العادي 15)')
    // a missing distance calibration does not make a blink alert "not sure"
    expect(makeReceipt({ t: 1, type: 'low_blink' }, s, false)!.confidence).toBe('confident')
    expect(makeReceipt({ t: 1, type: 'low_blink' }, { ...s, confidence: 'not_sure' }, true)!.confidence).toBe('not_sure')
    expect(receiptText(makeReceipt({ t: 1, type: 'long_stare' }, s, true)!).evidence).toBe('12 ثانية من غير رمش')
  })
  it('events that are not alerts give no receipt', () => {
    expect(makeReceipt({ t: 1, type: 'back_ok' }, s, true)).toBeNull()
    expect(makeReceipt({ t: 1, type: 'eyes_closed_ok' }, s, true)).toBeNull()
  })
})
