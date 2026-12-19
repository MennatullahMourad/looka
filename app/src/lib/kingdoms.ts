// Semester kingdoms (PROJECT.md decision 2026-11-03; sources chosen by Menna 2026-11-21).
//   * One kingdom per school term. The child collects stars (the "coins" of the decision; the design
//     board draws them as stars). The NEXT kingdom opens only when the term has ended AND the child
//     reached the kingdom's star target.
//   * Stars come ONLY from things LOOKA can check or a parent confirms:
//       a story picture question answered right (once per question)  STAR_RULES.storyQuestion
//       a transition (study / sleep) done: eye break + parent PIN     STAR_RULES.transitionDone
//       a parent confirms the child studied                            STAR_RULES.parentConfirmedStudy
//     Rest alerts NEVER give stars (a child could stare on purpose to get them).
//   * Stars never buy screen time; the big rewards stay offline activities (docs/IDEA.md Part 4).
//   * Kept on the child's phone only (localStorage): CONTRACT §4 sends only the summary + schedules.
//   * Demo mode (clearly labelled, parent settings): "the term ended now", so the opening can be shown.
// The numbers below are first proposals, to be tuned after the demo.
import { useSyncExternalStore } from 'react'

export const STAR_RULES = {
  storyQuestion: 1,
  transitionDone: 3,
  parentConfirmedStudy: 5,
} as const
export type StarSource = keyof typeof STAR_RULES

export type Kingdom = {
  id: string
  name: string
  /** under assets/ (856 x 1837 layout; the files are 1445 x 3100 since 2026-11-28, same proportions); if it cannot be loaded the map shows kingdom 1's picture + `tint` */
  background: string
  /** CSS filter for a kingdom that still uses another kingdom's picture */
  tint?: string
  /** stars needed (with the end of the term) to open the next kingdom */
  target: number
  stations: string[]
  /** platform centres on the picture (856 x 1837 source px), bottom -> top; the last one is the castle */
  stops: { x: number; y: number }[]
}

export const KINGDOMS: Kingdom[] = [
  {
    id: 'sky',
    name: 'مملكة الجزر الطايرة',
    background: 'backgrounds/map.jpg',
    target: 60,
    stations: ['البداية', 'جزيرة الحكايات', 'جسر النجوم', 'غابة العيون', 'برج الساعة', 'القلعة'],
    stops: [{ x: 315, y: 1615 }, { x: 600, y: 1430 }, { x: 280, y: 1160 }, { x: 590, y: 920 }, { x: 343, y: 620 }, { x: 465, y: 320 }],
  },
  {
    id: 'sunset',
    name: 'مملكة الغروب',
    background: 'backgrounds/map-2.jpg', // drawn for LOOKA (Menna, 2026-11-21)
    tint: 'hue-rotate(150deg) saturate(1.1)', // only if map-2.jpg cannot be loaded
    target: 60,
    stations: ['البوابة', 'وادي الألوان', 'نهر القمر', 'تل الأصوات', 'منارة الرسم', 'القلعة'],
    // measured on map-2.jpg (centres of the cream platforms)
    stops: [{ x: 287, y: 1616 }, { x: 638, y: 1250 }, { x: 258, y: 1029 }, { x: 646, y: 818 }, { x: 245, y: 683 }, { x: 454, y: 338 }],
  },
]

/** End of the current Egyptian school term after `ms` (term 1 ends ~20 Jan, term 2 ~15 Jun). Local time. */
export function nextTermEnd(ms: number): number {
  const d = new Date(ms)
  const y = d.getFullYear()
  const candidates = [new Date(y, 0, 20), new Date(y, 5, 15), new Date(y + 1, 0, 20)].map((x) => x.getTime())
  return candidates.find((t) => t > ms) ?? candidates[2]!
}

export type StarsState = {
  /** index in KINGDOMS of the kingdom being played */
  kingdom: number
  /** stars per kingdom id */
  stars: Record<string, number>
  /** keys of things already paid (a question, a transition, a confirmation), so nothing pays twice */
  paid: string[]
  /** end of the current term (ms) */
  termEndsAt: number
  /** kingdom index opened most recently and not shown yet (map celebration) */
  justOpened: number | null
  /** true while the term end was forced by the demo button */
  demo: boolean
}

export function initialStars(now: number): StarsState {
  return { kingdom: 0, stars: {}, paid: [], termEndsAt: nextTermEnd(now), justOpened: null, demo: false }
}

export function sanitizeStars(raw: unknown, now: number): StarsState {
  const r = (typeof raw === 'object' && raw !== null ? raw : {}) as Record<string, unknown>
  const base = initialStars(now)
  const stars: Record<string, number> = {}
  if (typeof r.stars === 'object' && r.stars !== null) {
    for (const k of KINGDOMS) {
      const v = (r.stars as Record<string, unknown>)[k.id]
      if (typeof v === 'number' && Number.isFinite(v) && v >= 0) stars[k.id] = Math.floor(v)
    }
  }
  const kingdom = typeof r.kingdom === 'number' && r.kingdom >= 0 && r.kingdom < KINGDOMS.length ? Math.floor(r.kingdom) : 0
  return {
    kingdom,
    stars,
    paid: Array.isArray(r.paid) ? r.paid.filter((x): x is string => typeof x === 'string').slice(-2000) : [],
    termEndsAt: typeof r.termEndsAt === 'number' && Number.isFinite(r.termEndsAt) ? r.termEndsAt : base.termEndsAt,
    justOpened: typeof r.justOpened === 'number' && r.justOpened > 0 && r.justOpened < KINGDOMS.length ? r.justOpened : null,
    demo: r.demo === true,
  }
}

export function starsIn(s: StarsState, k = s.kingdom): number {
  const kingdom = KINGDOMS[k]
  return kingdom ? (s.stars[kingdom.id] ?? 0) : 0
}

/** Stations reached: station i (0-based) is reached at target * i / (n - 1); the castle = the target. */
export function stationsReached(stars: number, k: Kingdom): number {
  const n = k.stations.length
  let reached = 0
  for (let i = 0; i < n; i++) if (stars >= Math.ceil((k.target * i) / (n - 1))) reached = i + 1
  return reached
}

export function starsToNextStation(stars: number, k: Kingdom): number | null {
  const n = k.stations.length
  for (let i = 0; i < n; i++) {
    const need = Math.ceil((k.target * i) / (n - 1))
    if (stars < need) return need - stars
  }
  return null
}

/** Add stars for `key` once. Returns the new state (unchanged if already paid). */
export function earn(s: StarsState, source: StarSource, key: string): StarsState {
  const fullKey = `${source}:${key}`
  if (s.paid.includes(fullKey)) return s
  const id = KINGDOMS[s.kingdom]!.id
  return { ...s, stars: { ...s.stars, [id]: (s.stars[id] ?? 0) + STAR_RULES[source] }, paid: [...s.paid, fullKey] }
}

/**
 * At or after the end of the term: open the next kingdom if the target was reached, then start the
 * next term. Without the target the child keeps the same kingdom (and its stars) for the next term.
 */
export function checkTerm(s: StarsState, now: number): StarsState {
  if (now < s.termEndsAt) return s
  const k = KINGDOMS[s.kingdom]!
  const opens = starsIn(s) >= k.target && s.kingdom + 1 < KINGDOMS.length
  return {
    ...s,
    kingdom: opens ? s.kingdom + 1 : s.kingdom,
    justOpened: opens ? s.kingdom + 1 : s.justOpened,
    termEndsAt: nextTermEnd(now),
    demo: false,
  }
}

// ---- store (child's phone) ----
const KEY = 'looka.stars.v1'

export function createStarsStore(now: () => number = Date.now, storage: Pick<Storage, 'getItem' | 'setItem'> | null = typeof localStorage === 'undefined' ? null : localStorage) {
  let state: StarsState
  try {
    const text = storage?.getItem(KEY)
    state = text ? sanitizeStars(JSON.parse(text), now()) : initialStars(now())
  } catch {
    state = initialStars(now())
  }
  const listeners = new Set<() => void>()
  const set = (next: StarsState) => {
    if (next === state) return
    state = next
    try {
      storage?.setItem(KEY, JSON.stringify(state))
    } catch {
      // storage blocked: this session only
    }
    listeners.forEach((l) => l())
  }
  return {
    get: () => state,
    subscribe(l: () => void) {
      listeners.add(l)
      return () => {
        listeners.delete(l)
      }
    },
    earn(source: StarSource, key: string) {
      set(earn(checkTerm(state, now()), source, key))
    },
    /** call when the map opens (and on app start) */
    check() {
      set(checkTerm(state, now()))
    },
    seenOpening() {
      if (state.justOpened !== null) set({ ...state, justOpened: null })
    },
    /** the parent sets the real end of the term (local date at 00:00 of the next day) */
    setTermEnd(ms: number) {
      if (Number.isFinite(ms)) set({ ...state, termEndsAt: ms })
    },
    /** DEMO ONLY (labelled in the UI): the term ends now */
    demoEndTerm() {
      set(checkTerm({ ...state, termEndsAt: now(), demo: true }, now()))
    },
    /** DEMO ONLY: add stars without a source, to show the opening quickly */
    demoAddStars(n: number) {
      const id = KINGDOMS[state.kingdom]!.id
      set({ ...state, stars: { ...state.stars, [id]: (state.stars[id] ?? 0) + n }, demo: true })
    },
  }
}

export const starsStore = createStarsStore()

export function useStars(): StarsState {
  return useSyncExternalStore(starsStore.subscribe, starsStore.get)
}
