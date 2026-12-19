import { describe, expect, it } from 'vitest'
import { addClaim, answerClaim, claimLabel, cleanLesson, pendingClaims, sanitizeClaims } from './studyClaims.ts'

describe('study claims', () => {
  it('labels the claim with subject and lesson', () => {
    expect(claimLabel({ subject: 'علوم', lesson: 'البناء الضوئي' })).toBe('علوم: درس البناء الضوئي')
    expect(claimLabel({ subject: 'رياضيات', lesson: '' })).toBe('رياضيات')
    expect(claimLabel({ subject: 'حاجة تانية', lesson: 'الكسور' })).toBe('درس الكسور')
  })
  it('cleans and caps the typed lesson', () => {
    expect(cleanLesson('  الجمع   والطرح ')).toBe('الجمع والطرح')
    expect(cleanLesson('ا'.repeat(100))).toHaveLength(40)
  })
  it('answers a pending claim once', () => {
    let list = addClaim([], 'عربي', '', 1000)
    list = addClaim(list, 'علوم', 'النبات', 2000)
    expect(pendingClaims(list).map((c) => c.id)).toEqual(['c2000', 'c1000'])
    list = answerClaim(list, 'c2000', 'confirmed')
    list = answerClaim(list, 'c2000', 'not_yet') // already answered: unchanged
    expect(list.find((c) => c.id === 'c2000')!.status).toBe('confirmed')
    expect(pendingClaims(list).map((c) => c.id)).toEqual(['c1000'])
  })
  it('drops broken stored data', () => {
    expect(sanitizeClaims('x')).toEqual([])
    expect(sanitizeClaims([{ id: 'a', subject: 'دين', at: 1, status: 'weird' }, { id: 2 }])).toEqual([
      { id: 'a', subject: 'دين', lesson: '', at: 1, status: 'pending' },
    ])
  })
})
