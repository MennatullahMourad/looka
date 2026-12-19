// Parent linking (PROJECT.md task "Parent linking (6-digit code) + Firebase sync of schedule/summary").
//
// Two phones, one Firestore project (free Spark plan), anonymous sign-in on both (no names, no e-mails):
//   child phone  -> creates links/{code} (6 digits, valid LINK_TTL_MS) and keeps children/{childUid} up to date
//   parent phone -> enters the code -> children/{childUid}/parents/{parentUid} -> reads the summary,
//                   may change only the schedule and the two on/off switches
// Rules that enforce this: firestore.rules (repo root). Only numbers and settings are sent:
// CONTRACT §4 "only this summary and schedules go to Firebase": never frames or raw signals, never
// the child's name, the PIN or the glasses answer (decision 2026-11-02).
import { sanitizeHistory } from '../lib/todayStats.ts'
import type { Schedule } from '../lib/transition.ts'

export const LINK_TTL_MS = 10 * 60 * 1000
export const CODE_RE = /^\d{6}$/

/** 6 random digits; `rand` returns 0 <= x < 1 (crypto-based in the app, fixed in tests). */
export function makeCode(rand: () => number): string {
  let s = ''
  for (let i = 0; i < 6; i++) s += Math.min(9, Math.floor(rand() * 10)).toString()
  return s
}

export function cryptoRandom(): number {
  const a = new Uint32Array(1)
  crypto.getRandomValues(a)
  return (a[0] ?? 0) / 2 ** 32
}

/** Arabic-Indic digits are accepted too (the parent may type them); spaces are ignored. */
export function normalizeCode(input: string): string {
  return input
    .replace(/[٠-٩]/g, (d) => String(d.charCodeAt(0) - 0x0660))
    .replace(/\s+/g, '')
}

/** CONTRACT §4: the only data that leaves the child's phone besides the schedule. */
export type { DailySummary } from '../eye/types.ts'
import type { DailySummary } from '../eye/types.ts'

export type RemoteSettings = {
  schedule: Schedule
  studyOn: boolean
  sleepOn: boolean
}

/** children/{childUid}: the schedule (+ its two switches) and today's summary. No name, no glasses, no PIN. */
export type ChildDoc = RemoteSettings & {
  today: DailySummary | null
  /** the last 7 days, oldest first (weekly report on the parent phone, 2026-11-30); written apart from `today` */
  week?: DailySummary[]
  /** who changed the settings last, so the child phone applies only the parent's changes */
  settingsBy: 'child' | 'parent'
  settingsAt: number
  updatedAt: number
}

/** What each phone remembers about the link (localStorage). */
/** A child linked on a parent phone. `name` is typed by the parent and kept on the parent phone only. */
export type LinkedChild = { uid: string; name: string }

/** parent: `childUid` = the child shown now; `children` = every linked child (Menna 2026-11-28: several children) */
export type LinkRole =
  | { role: 'child'; childUid: string }
  | { role: 'parent'; childUid: string; children: LinkedChild[] }

/** The Firestore calls, behind an interface so the logic is tested with an in-memory fake. */
export interface LinkBackend {
  /** anonymous sign-in (kept between app starts); returns this phone's uid */
  signIn(): Promise<string>
  /** child: publish a code for `childUid`; the backend rejects a code that is already taken */
  createLink(code: string, childUid: string, expiresAt: number): Promise<void>
  /** parent: claim a code; resolves to the child's uid, or null if the code is unknown or expired */
  claimLink(code: string, parentUid: string, now: number): Promise<string | null>
  /** child: write the whole child document (settings changed on the child phone, or first write) */
  writeChild(childUid: string, doc: ChildDoc): Promise<void>
  /** child: update only today's summary, so a parent's settings change is never overwritten */
  writeSummary(childUid: string, today: DailySummary, updatedAt: number): Promise<void>
  /** child: the last 7 days for the parent's weekly report (optional: older backends skip it) */
  writeWeek?(childUid: string, week: DailySummary[], updatedAt: number): Promise<void>
  /** parent: change only the settings fields */
  writeSettings(childUid: string, settings: RemoteSettings, at: number): Promise<void>
  /** live child document; null while it does not exist or is not readable */
  watchChild(childUid: string, onDoc: (doc: ChildDoc | null) => void): () => void
  /** child: how many parent phones are linked */
  countParents(childUid: string): Promise<number>
  /** child: remove every linked parent phone */
  unlinkAll(childUid: string): Promise<void>
}

/** Keep only valid fields from a remote document (old app versions, hand edits). */
export function sanitizeChildDoc(raw: unknown): ChildDoc | null {
  if (typeof raw !== 'object' || raw === null) return null
  const d = raw as Record<string, unknown>
  const s = (typeof d.schedule === 'object' && d.schedule !== null ? d.schedule : {}) as Record<string, unknown>
  const hhmm = (v: unknown) => (typeof v === 'string' && /^([01]\d|2[0-3]):[0-5]\d$/.test(v) ? v : null)
  const studyAt = hhmm(s.studyAt)
  const sleepAt = hhmm(s.sleepAt)
  if (!studyAt || !sleepAt) return null
  const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : 0)
  let today: DailySummary | null = null
  if (typeof d.today === 'object' && d.today !== null) {
    const t = d.today as Record<string, unknown>
    const b = (typeof t.eyeBreaks === 'object' && t.eyeBreaks !== null ? t.eyeBreaks : {}) as Record<string, unknown>
    if (typeof t.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(t.date)) {
      today = {
        date: t.date,
        screenMin: num(t.screenMin),
        eyeBreaks: { done: num(b.done), planned: num(b.planned) },
        tooCloseAlerts: num(t.tooCloseAlerts),
        longestSessionMin: num(t.longestSessionMin),
        visualLoad: t.visualLoad === 'high' || t.visualLoad === 'medium' ? t.visualLoad : 'low',
        storiesFinished: num(t.storiesFinished),
      }
    }
  }
  return {
    schedule: { studyAt, sleepAt },
    studyOn: d.studyOn !== false,
    sleepOn: d.sleepOn !== false,
    today,
    week: sanitizeHistory(d.week).slice(-7),
    settingsBy: d.settingsBy === 'parent' ? 'parent' : 'child',
    settingsAt: num(d.settingsAt),
    updatedAt: num(d.updatedAt),
  }
}

/**
 * Child phone: should it take the settings from the remote document? Only when a PARENT changed them
 * and this exact change (its settingsAt stamp, from the parent's clock) was not applied yet. Comparing
 * stamps for equality, not order, keeps it right when the two phones' clocks differ.
 */
export function shouldApplyRemote(doc: ChildDoc, lastAppliedParentAt: number | null): boolean {
  return doc.settingsBy === 'parent' && doc.settingsAt !== lastAppliedParentAt
}

export function sameSettings(a: RemoteSettings, b: RemoteSettings): boolean {
  return a.schedule.studyAt === b.schedule.studyAt && a.schedule.sleepAt === b.schedule.sleepAt &&
    a.studyOn === b.studyOn && a.sleepOn === b.sleepOn
}
