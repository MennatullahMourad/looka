// The child's profile and the parent's settings, kept ON THE CHILD'S PHONE only
// (decision 2026-11-02: the glasses answer is not sent to Firebase).
// Stored in the web view's localStorage, which persists inside the Capacitor app. Every read and
// write is wrapped: if storage is blocked the app still works for this session (in memory).
import { useSyncExternalStore } from 'react'
import { parseHHmm, type Schedule } from './transition.ts'

export type Glasses = 'always' | 'no'
/** asked in the setup (decision 2026-11-21): the app talks to a boy or a girl («بص / بصّي»). */
export type ChildGender = 'boy' | 'girl'

export type Profile = {
  childName: string
  /** what Looka calls the child (a pet name); empty = the name */
  nickname: string
  /** '' = not answered yet: the masculine form is used, as before */
  gender: ChildGender | ''
  /** does the child wear glasses while using screens (asked once, by the parent) */
  glasses: Glasses
  schedule: Schedule
  /** the parent can turn each transition off (design board: switches on the parent page) */
  studyOn: boolean
  sleepOn: boolean
  setupDone: boolean
}

const KEY = 'looka.profile.v1'
export const DEFAULT_PROFILE: Profile = {
  childName: '',
  nickname: '',
  gender: '',
  glasses: 'no',
  schedule: { studyAt: '19:30', sleepAt: '21:30' },
  studyOn: true,
  sleepOn: true,
  setupDone: false,
}

/** Keep only valid fields from stored data (it may be old, edited or broken). */
export function sanitizeProfile(raw: unknown): Profile {
  const p = (typeof raw === 'object' && raw !== null ? raw : {}) as Record<string, unknown>
  const sched = (typeof p.schedule === 'object' && p.schedule !== null ? p.schedule : {}) as Record<string, unknown>
  const time = (v: unknown, fallback: string) => (typeof v === 'string' && parseHHmm(v) !== null ? v : fallback)
  return {
    childName: typeof p.childName === 'string' ? p.childName.trim().slice(0, 30) : '',
    nickname: typeof p.nickname === 'string' ? p.nickname.trim().slice(0, 20) : '',
    gender: p.gender === 'boy' || p.gender === 'girl' ? p.gender : '',
    glasses: p.glasses === 'always' ? 'always' : 'no',
    schedule: {
      studyAt: time(sched.studyAt, DEFAULT_PROFILE.schedule.studyAt),
      sleepAt: time(sched.sleepAt, DEFAULT_PROFILE.schedule.sleepAt),
    },
    studyOn: p.studyOn !== false,
    sleepOn: p.sleepOn !== false,
    setupDone: p.setupDone === true,
  }
}

function load(): Profile {
  try {
    const text = localStorage.getItem(KEY)
    return text ? sanitizeProfile(JSON.parse(text)) : DEFAULT_PROFILE
  } catch {
    return DEFAULT_PROFILE
  }
}

let profile: Profile = typeof localStorage === 'undefined' ? DEFAULT_PROFILE : load()
const listeners = new Set<() => void>()

export const profileStore = {
  get: () => profile,
  subscribe(listener: () => void) {
    listeners.add(listener)
    return () => {
      listeners.delete(listener)
    }
  },
  update(changes: Partial<Profile>) {
    profile = sanitizeProfile({ ...profile, ...changes })
    try {
      localStorage.setItem(KEY, JSON.stringify(profile))
    } catch {
      // storage blocked: keep the change for this session only
    }
    listeners.forEach((l) => l())
  },
}

export function useProfile(): Profile {
  return useSyncExternalStore(profileStore.subscribe, profileStore.get)
}

/** The pet name, else the name, else "بطل" / "بطلة". */
export function displayName(p: Pick<Profile, 'childName' | 'nickname' | 'gender'>): string {
  return p.nickname || p.childName || (p.gender === 'girl' ? 'بطلة' : 'بطل')
}

/** Pick the text for the child's gender: g(p, 'بص', 'بصّي'). Not answered = the boy form (as before). */
export function g(p: Pick<Profile, 'gender'>, boy: string, girl: string): string {
  return p.gender === 'girl' ? girl : boy
}

/** The map title: «مملكة سلمى» (Menna's idea, 2026-11-21). */
export function kingdomTitle(p: Pick<Profile, 'childName' | 'nickname' | 'gender'>): string {
  return p.nickname || p.childName ? `مملكة ${displayName(p)}` : 'مملكتك'
}

/** For components: `const t = useG(); t('بص', 'بصّي')`. */
export function useG(): (boy: string, girl: string) => string {
  const p = useProfile()
  return (boy, girl) => g(p, boy, girl)
}
