// "I studied" claims (Menna 2026-11-28, demo note: the child had no button to say they studied).
// The child picks the subject (and may type the lesson); the claim waits on the parent page, where
// a parent answers «أيوه» (STAR_RULES.parentConfirmedStudy stars, once per claim) or «لسه».
// Kept on the child's phone only (localStorage), like the stars.
import { useSyncExternalStore } from 'react'

export const SUBJECTS = ['عربي', 'إنجليزي', 'رياضيات', 'علوم', 'دراسات', 'دين', 'حاجة تانية'] as const

export type ClaimStatus = 'pending' | 'confirmed' | 'not_yet'
export type StudyClaim = { id: string; subject: string; lesson: string; at: number; status: ClaimStatus }

const KEY = 'looka.studyClaims'
const MAX_KEEP = 30
export const LESSON_MAX = 40

export function cleanLesson(text: string): string {
  return text.replace(/\s+/g, ' ').trim().slice(0, LESSON_MAX)
}

/** «علوم: درس البناء الضوئي», «رياضيات», or just the lesson when the subject is «حاجة تانية». */
export function claimLabel(c: Pick<StudyClaim, 'subject' | 'lesson'>): string {
  const other = c.subject === 'حاجة تانية'
  if (!c.lesson) return other ? 'حاجة' : c.subject
  return other ? `درس ${c.lesson}` : `${c.subject}: درس ${c.lesson}`
}

export function sanitizeClaims(raw: unknown): StudyClaim[] {
  if (!Array.isArray(raw)) return []
  const out: StudyClaim[] = []
  for (const r of raw) {
    if (!r || typeof r !== 'object') continue
    const c = r as Record<string, unknown>
    if (typeof c.id !== 'string' || typeof c.subject !== 'string' || typeof c.at !== 'number') continue
    const status: ClaimStatus = c.status === 'confirmed' || c.status === 'not_yet' ? c.status : 'pending'
    out.push({ id: c.id, subject: c.subject, lesson: typeof c.lesson === 'string' ? cleanLesson(c.lesson) : '', at: c.at, status })
  }
  return out.slice(-MAX_KEEP)
}

export function addClaim(list: StudyClaim[], subject: string, lesson: string, at: number): StudyClaim[] {
  const claim: StudyClaim = { id: `c${at}`, subject, lesson: cleanLesson(lesson), at, status: 'pending' }
  return [...list, claim].slice(-MAX_KEEP)
}

export function answerClaim(list: StudyClaim[], id: string, status: Exclude<ClaimStatus, 'pending'>): StudyClaim[] {
  return list.map((c) => (c.id === id && c.status === 'pending' ? { ...c, status } : c))
}

/** newest first */
export function pendingClaims(list: StudyClaim[]): StudyClaim[] {
  return list.filter((c) => c.status === 'pending').sort((a, b) => b.at - a.at)
}

function load(): StudyClaim[] {
  try {
    const text = localStorage.getItem(KEY)
    return text ? sanitizeClaims(JSON.parse(text)) : []
  } catch {
    return []
  }
}

let claims: StudyClaim[] = typeof localStorage === 'undefined' ? [] : load()
const listeners = new Set<() => void>()
function set(next: StudyClaim[]) {
  claims = next
  try {
    localStorage.setItem(KEY, JSON.stringify(claims))
  } catch {
    // storage blocked: keep it for this session only
  }
  listeners.forEach((l) => l())
}

export const claimsStore = {
  get: () => claims,
  subscribe(l: () => void) {
    listeners.add(l)
    return () => {
      listeners.delete(l)
    }
  },
  add(subject: string, lesson: string, at = Date.now()) {
    set(addClaim(claims, subject, lesson, at))
  },
  answer(id: string, status: Exclude<ClaimStatus, 'pending'>) {
    set(answerClaim(claims, id, status))
  },
}

export function useClaims(): StudyClaim[] {
  return useSyncExternalStore(claimsStore.subscribe, claimsStore.get)
}
