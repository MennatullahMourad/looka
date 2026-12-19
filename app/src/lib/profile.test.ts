import { describe, expect, it } from 'vitest'
import { DEFAULT_PROFILE, displayName, g, kingdomTitle, sanitizeProfile } from './profile.ts'

describe('sanitizeProfile', () => {
  it('returns the defaults for missing or broken data', () => {
    expect(sanitizeProfile(null)).toEqual(DEFAULT_PROFILE)
    expect(sanitizeProfile('x')).toEqual(DEFAULT_PROFILE)
    expect(sanitizeProfile({ schedule: 5 })).toEqual(DEFAULT_PROFILE)
  })

  it('keeps valid fields and fixes bad ones', () => {
    const p = sanitizeProfile({
      childName: '  سلمى  ',
      glasses: 'always',
      schedule: { studyAt: '18:00', sleepAt: '25:99' },
      setupDone: true,
      extra: 'ignored',
    })
    expect(p).toEqual({
      childName: 'سلمى',
      nickname: '',
      gender: '',
      glasses: 'always',
      schedule: { studyAt: '18:00', sleepAt: DEFAULT_PROFILE.schedule.sleepAt },
      studyOn: true,
      sleepOn: true,
      setupDone: true,
    })
  })

  it('caps the name length and only accepts the two glasses answers', () => {
    expect(sanitizeProfile({ childName: 'a'.repeat(50) }).childName).toHaveLength(30)
    expect(sanitizeProfile({ glasses: 'sometimes' }).glasses).toBe('no')
  })
})

describe('displayName', () => {
  it('falls back to "بطل" when no name was entered', () => {
    expect(displayName(DEFAULT_PROFILE)).toBe('بطل')
    expect(displayName({ ...DEFAULT_PROFILE, childName: 'آدم' })).toBe('آدم')
  })
})

describe('gender and pet name (2026-11-21)', () => {
  it('keeps only boy / girl, trims the pet name', () => {
    expect(sanitizeProfile({ gender: 'girl', nickname: '  سوسو ' })).toMatchObject({ gender: 'girl', nickname: 'سوسو' })
    expect(sanitizeProfile({ gender: 'x' }).gender).toBe('')
  })
  it('g() picks the girl text only for a girl; not answered = boy text', () => {
    expect(g({ gender: 'girl' }, 'بص', 'بصّي')).toBe('بصّي')
    expect(g({ gender: 'boy' }, 'بص', 'بصّي')).toBe('بص')
    expect(g({ gender: '' }, 'بص', 'بصّي')).toBe('بص')
  })
  it('the pet name comes first, and the kingdom is named after the child', () => {
    const p = { ...DEFAULT_PROFILE, childName: 'سلمى', nickname: 'سوسو', gender: 'girl' as const }
    expect(displayName(p)).toBe('سوسو')
    expect(kingdomTitle(p)).toBe('مملكة سوسو')
    expect(displayName({ ...DEFAULT_PROFILE, gender: 'girl' })).toBe('بطلة')
    expect(kingdomTitle(DEFAULT_PROFILE)).toBe('مملكتك')
  })
})
