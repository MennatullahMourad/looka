// Today's CONTRACT §4 DailySummary on the child's phone (what the parent phone sees after linking).
// Fed from the eye plugin (about one eyeState per second, eyeEvent alerts) and from the screens
// (a rest break finished, a story finished). Numbers only; resets when the local date changes.
// localStorage, like profile.ts. Mapping, until CONTRACT v0.2 says otherwise:
//   screenMin          = seconds with eyeState (the eye service runs while the phone is in use) / 60
//   eyeBreaks.planned  = rest alerts fired (low_blink, long_stare, eyes_tired)
//   eyeBreaks.done     = rest breaks the child waited out to the end (RestAlert / Lock eye break)
//   tooCloseAlerts     = too_close events
//   longestSessionMin  = max eyeState.sessionMin
//   visualLoad         = last eyeState.visualLoad: < 40 low, < 70 medium (HIGH_LOAD), else high
//   storiesFinished    = calls to storyFinished() (the reader, Shaimaa)
import { useSyncExternalStore } from 'react'
import type { DailySummary, EyeEvent, EyeState } from '../eye/types.ts'

const KEY = 'looka.today.v2'
/** the finished days (weekly report, Menna 2026-11-29): the last HISTORY_DAYS DailySummary, oldest first */
const HISTORY_KEY = 'looka.days.v1'
export const HISTORY_DAYS = 14
const REST_KINDS = new Set(['low_blink', 'long_stare', 'eyes_tired'])

type Raw = {
  date: string
  screenSec: number
  breaksDone: number
  breaksPlanned: number
  tooClose: number
  longestSessionMin: number
  visualLoad: number
  stories: number
}

export function localDate(ms: number): string {
  const d = new Date(ms)
  const p = (n: number) => String(n).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`
}

function empty(date: string): Raw {
  return { date, screenSec: 0, breaksDone: 0, breaksPlanned: 0, tooClose: 0, longestSessionMin: 0, visualLoad: 0, stories: 0 }
}

function sanitize(raw: unknown, today: string): Raw {
  const r = (typeof raw === 'object' && raw !== null ? raw : {}) as Record<string, unknown>
  if (r.date !== today) return empty(today)
  return sanitizeAnyDay(r, today)
}

/** the stored day as it is, whatever its date (a finished day going to the history) */
function sanitizeAnyDay(r: Record<string, unknown>, date: string): Raw {
  const n = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : 0)
  return {
    date,
    screenSec: n(r.screenSec),
    breaksDone: n(r.breaksDone),
    breaksPlanned: n(r.breaksPlanned),
    tooClose: n(r.tooClose),
    longestSessionMin: n(r.longestSessionMin),
    visualLoad: Math.min(100, n(r.visualLoad)),
    stories: n(r.stories),
  }
}

export function loadLevel(v: number): DailySummary['visualLoad'] {
  return v >= 70 ? 'high' : v >= 40 ? 'medium' : 'low'
}

export function summarize(r: Raw): DailySummary {
  return {
    date: r.date,
    screenMin: Math.round(r.screenSec / 60),
    // a lock eye break is done without a rest alert before it, so planned is at least done
    eyeBreaks: { done: r.breaksDone, planned: Math.max(r.breaksPlanned, r.breaksDone) },
    tooCloseAlerts: r.tooClose,
    longestSessionMin: Math.round(r.longestSessionMin),
    visualLoad: loadLevel(r.visualLoad),
    storiesFinished: r.stories,
  }
}

const DATE_RE = /^\d{4}-\d{2}-\d{2}$/

/** keep valid DailySummary entries, one per date, oldest first, at most HISTORY_DAYS */
export function sanitizeHistory(raw: unknown): DailySummary[] {
  if (!Array.isArray(raw)) return []
  const byDate = new Map<string, DailySummary>()
  for (const d of raw) {
    if (typeof d !== 'object' || d === null) continue
    const r = d as Record<string, unknown>
    if (typeof r.date !== 'string' || !DATE_RE.test(r.date)) continue
    const b = (typeof r.eyeBreaks === 'object' && r.eyeBreaks !== null ? r.eyeBreaks : {}) as Record<string, unknown>
    const n = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : 0)
    byDate.set(r.date, {
      date: r.date,
      screenMin: n(r.screenMin),
      eyeBreaks: { done: n(b.done), planned: n(b.planned) },
      tooCloseAlerts: n(r.tooCloseAlerts),
      longestSessionMin: n(r.longestSessionMin),
      visualLoad: r.visualLoad === 'high' || r.visualLoad === 'medium' ? r.visualLoad : 'low',
      storiesFinished: n(r.storiesFinished),
    })
  }
  return [...byDate.values()].sort((a, b) => a.date.localeCompare(b.date)).slice(-HISTORY_DAYS)
}

export function createTodayStats(
  now: () => number = Date.now,
  storage: Pick<Storage, 'getItem' | 'setItem'> | null = typeof localStorage === 'undefined' ? null : localStorage,
) {
  let raw: Raw = empty(localDate(now()))
  let history: DailySummary[] = []
  try {
    history = sanitizeHistory(JSON.parse(storage?.getItem(HISTORY_KEY) ?? '[]'))
  } catch {
    history = []
  }
  function archive(day: Raw) {
    if (day.screenSec === 0 && day.breaksDone === 0 && day.tooClose === 0 && day.stories === 0) return // nothing happened
    history = sanitizeHistory([...history, summarize(day)])
    try {
      storage?.setItem(HISTORY_KEY, JSON.stringify(history))
    } catch {
      // storage blocked: keep in memory
    }
  }
  try {
    const text = storage?.getItem(KEY)
    if (text) {
      const stored = JSON.parse(text) as Record<string, unknown>
      const today = localDate(now())
      if (stored && typeof stored.date === 'string' && DATE_RE.test(stored.date) && stored.date !== today) {
        archive(sanitizeAnyDay(stored, stored.date)) // the app was closed over midnight: keep that day
      }
      raw = sanitize(stored, today)
    }
  } catch {
    // broken or blocked storage: start from zero
  }
  let summary = summarize(raw)
  const listeners = new Set<() => void>()
  let lastSave = 0

  function roll() {
    const d = localDate(now())
    if (raw.date !== d) {
      archive(raw)
      raw = empty(d)
    }
  }
  function changed(force = false) {
    const next = summarize(raw)
    const t = now()
    if (force || t - lastSave > 10_000) {
      lastSave = t
      try {
        storage?.setItem(KEY, JSON.stringify(raw))
      } catch {
        // storage blocked: keep in memory
      }
    }
    if (JSON.stringify(next) === JSON.stringify(summary)) return // nothing a reader would see changed
    summary = next
    listeners.forEach((l) => l())
  }

  return {
    get: () => summary,
    /** finished days, oldest first (not today) */
    history: () => history,
    subscribe(l: () => void) {
      listeners.add(l)
      return () => {
        listeners.delete(l)
      }
    },
    /** one eyeState = about one second of screen time */
    onState(s: EyeState) {
      roll()
      raw.screenSec += 1
      raw.longestSessionMin = Math.max(raw.longestSessionMin, s.sessionMin)
      if (s.reliable) raw.visualLoad = s.visualLoad
      changed()
    },
    onEvent(e: EyeEvent) {
      roll()
      if (e.type === 'too_close') raw.tooClose += 1
      else if (REST_KINDS.has(e.type)) raw.breaksPlanned += 1
      else return
      changed(true)
    },
    /** the child waited a rest break out to the end */
    breakDone() {
      roll()
      raw.breaksDone += 1
      changed(true)
    },
    /** the reader calls this when a story is finished */
    storyFinished() {
      roll()
      raw.stories += 1
      changed(true)
    },
  }
}

export type TodayStats = ReturnType<typeof createTodayStats>
export const todayStats = createTodayStats()

export function useTodayStats(): DailySummary {
  return useSyncExternalStore(todayStats.subscribe, todayStats.get)
}
