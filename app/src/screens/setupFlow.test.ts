// Tests for the invariants that back the setup → calibrate routing flow.
// The navigation calls themselves live in Setup.tsx / CalibrationSetup.tsx (no jsdom here);
// these tests verify the pure-logic layer: confidence state and calibration flag transitions.
import { afterEach, describe, expect, it } from 'vitest'
import { CONFIDENCE_PARENT, calibration, confidenceOf, isCalibrated } from '../eye/confidence.ts'
import type { EyeState } from '../eye/types.ts'

const baseState: EyeState = {
  t: 0, reliable: true, distanceCm: 35, blinkRatePerMin: 10, blinkBaselinePerMin: 15,
  staringSec: 0, posture: 'sitting', lighting: 'ok', sessionMin: 5, visualLoad: 10,
}

afterEach(() => {
  calibration.set(false)
})

describe('setup → calibrate: distance shown as approximate until calibrated', () => {
  it('confidence is not_sure when calibration has not been done', () => {
    expect(confidenceOf(baseState, false)).toBe('not_sure')
  })

  it('the parent-facing not_sure text marks the distance as approximate', () => {
    expect(CONFIDENCE_PARENT.not_sure.why).toContain('تقريب')
  })

  it('isCalibrated is false when both sources are absent/false', () => {
    expect(isCalibrated(null, false)).toBe(false)
    expect(isCalibrated({ distanceCalibrated: false }, false)).toBe(false)
  })
})

describe('later: calibration skipped → prompt stays (not_sure persists)', () => {
  it('skipping calibration leaves the web flag false → not_sure remains', () => {
    // simulate "later" press: calibration flag is never set
    expect(calibration.get()).toBe(false)
    expect(confidenceOf(baseState, calibration.get())).toBe('not_sure')
  })
})

describe('success: calibration done → prompt gone (confident)', () => {
  it('after calibration.set(true) the confidence becomes confident', () => {
    calibration.set(true)
    expect(confidenceOf(baseState, calibration.get())).toBe('confident')
    expect(isCalibrated(null, calibration.get())).toBe(true)
  })

  it('plugin distanceCalibrated flag also clears the prompt', () => {
    expect(isCalibrated({ distanceCalibrated: true }, false)).toBe(true)
  })
})
