// "LOOKA says not sure" (decision 2026-10-28; CONTRACT §5.1–5.3 agreed 2026-11-30).
// 1. confidenceOf(): the state LOOKA shows the child and the parent. It uses `confidence` /
//    `distanceCalibrated` when the plugin sends them (§5.1, Kotlin not built yet), and otherwise works them
//    out the same way from the fields every plugin already sends:
//      no state                  -> monitoring_blocked («المراقبة واقفة»)
//      reliable = false          -> not_visible («مش شايفاك كويس 🙈», neutral: no blame, decision 2026-11-28)
//      distance not calibrated   -> not_sure (adult 1.17 cm iris, §5.2)
//      otherwise                 -> confident
// 2. Alert receipts: every alert keeps its reason and evidence for the parent (rate vs the child's own
//    baseline, distance, confidence), today only, on this phone (numbers only, never images).
import { useSyncExternalStore } from 'react'
import { count, W } from '../lib/arabicCount.ts'
import { localDate } from '../lib/todayStats.ts'
import type { EyeEvent, EyeEventType, EyeState } from './types.ts'

export type Confidence = 'confident' | 'not_sure' | 'not_visible' | 'monitoring_blocked'

// ---------------------------------------------------------------- calibrated flag (web fallback)
const CAL_KEY = 'looka.distanceCalibrated.v1'

function readCalibrated(): boolean {
  try {
    return typeof localStorage !== 'undefined' && localStorage.getItem(CAL_KEY) === '1'
  } catch {
    return false
  }
}
let calibrated = readCalibrated()
const calListeners = new Set<() => void>()

/** Set by the calibration screen when calibrate() succeeds (until the plugin sends distanceCalibrated). */
export const calibration = {
  get: () => calibrated,
  set(v: boolean) {
    calibrated = v
    try {
      localStorage.setItem(CAL_KEY, v ? '1' : '0')
    } catch {
      // storage blocked: this session only
    }
    calListeners.forEach((l) => l())
  },
  subscribe(l: () => void) {
    calListeners.add(l)
    return () => {
      calListeners.delete(l)
    }
  },
}

export function useCalibrated(): boolean {
  return useSyncExternalStore(calibration.subscribe, calibration.get)
}

/** The plugin's own flag wins; otherwise the web flag. */
export function isCalibrated(s: Pick<EyeState, 'distanceCalibrated'> | null, webFlag: boolean): boolean {
  return typeof s?.distanceCalibrated === 'boolean' ? s.distanceCalibrated : webFlag
}

export function confidenceOf(s: EyeState | null, webCalibrated: boolean): Confidence {
  if (s === null) return 'monitoring_blocked'
  if (s.confidence) return s.confidence
  if (!s.reliable) return 'not_visible'
  if (!isCalibrated(s, webCalibrated)) return 'not_sure'
  return 'confident'
}

/** Child-facing words (short, neutral). */
export const CONFIDENCE_CHILD: Record<Confidence, string> = {
  confident: 'لوكا شايفاك كويس',
  not_sure: 'لوكا مش متأكدة',
  not_visible: 'مش شايفاك كويس 🙈',
  monitoring_blocked: 'لوكا مش شغالة دلوقتي',
}

/** Parent-facing words, with why. */
export const CONFIDENCE_PARENT: Record<Confidence, { title: string; why: string }> = {
  confident: { title: 'متأكدة', why: 'الكاميرا شايفة كويس والمسافة متعايرة.' },
  not_sure: { title: 'مش متأكدة', why: 'المسافة محسوبة تقريبًا لحد ما تعايروها لطفلكم.' },
  not_visible: { title: 'مش شايفة', why: 'الكاميرا مش شايفة العين كويس دلوقتي (النور، أو الزاوية، أو مفيش حد قدامها).' },
  monitoring_blocked: { title: 'المراقبة واقفة', why: 'خدمة العين مش شغالة دلوقتي.' },
}

// ---------------------------------------------------------------- alert receipts
export type Receipt = {
  /** stable id "<type>@<t>" (CONTRACT §5.15 proposed): an alert stored by both the web and the native side is kept once */
  id?: string
  t: number
  type: EyeEventType
  confidence: Confidence
  distanceCm: number | null
  calibrated: boolean
  rate: number | null
  baseline: number | null
  staringSec: number | null
}

const ALERT_TYPES: readonly EyeEventType[] = ['too_close', 'low_blink', 'long_stare', 'eyes_tired']
const RECEIPT_KEY = 'looka.receipts.v1'
export const MAX_RECEIPTS = 500 // same cap as the native store (AlertReceipts.kt)

/** Old receipts (before ids) get the same id from type + t. */
export const receiptId = (r: Pick<Receipt, 'id' | 'type' | 't'>): string => r.id ?? `${r.type}@${r.t}`

/** a + b without the same id twice, the oldest (by t) dropped over the cap */
export function mergeReceipts(a: Receipt[], b: Receipt[], cap: number = MAX_RECEIPTS): Receipt[] {
  const byId = new Map<string, Receipt>()
  for (const r of [...a, ...b]) if (!byId.has(receiptId(r))) byId.set(receiptId(r), { ...r, id: receiptId(r) })
  return [...byId.values()].sort((x, y) => x.t - y.t).slice(-cap)
}

/** A receipt from the native side (§5.15), checked field by field; null if it is not one. */
export function asReceipt(x: unknown): Receipt | null {
  if (!x || typeof x !== 'object') return null
  const o = x as Record<string, unknown>
  const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : null)
  if (num(o.t) === null || !ALERT_TYPES.includes(o.type as EyeEventType)) return null
  const conf = o.confidence as Confidence
  if (!['confident', 'not_sure', 'not_visible', 'monitoring_blocked'].includes(conf)) return null
  return {
    id: typeof o.id === 'string' ? o.id : undefined,
    t: o.t as number,
    type: o.type as EyeEventType,
    confidence: conf,
    distanceCm: num(o.distanceCm),
    calibrated: o.calibrated === true,
    rate: num(o.rate),
    baseline: num(o.baseline),
    staringSec: num(o.staringSec),
  }
}

/** One receipt from an alert event and the state right before it; null for events that are not alerts. */
export function makeReceipt(e: EyeEvent, s: EyeState | null, webCalibrated: boolean): Receipt | null {
  if (!ALERT_TYPES.includes(e.type)) return null
  let confidence = confidenceOf(s, webCalibrated)
  // "not sure" from a missing distance calibration says nothing about blinking: only too_close keeps it
  if (e.type !== 'too_close' && confidence === 'not_sure' && !s?.confidence) confidence = 'confident'
  return {
    id: receiptId(e),
    t: e.t,
    type: e.type,
    confidence,
    distanceCm: e.type === 'too_close' ? (e.value ?? s?.distanceCm ?? null) : null,
    calibrated: isCalibrated(s, webCalibrated),
    rate: s?.blinkRatePerMin ?? null,
    baseline: s?.blinkBaselinePerMin ?? null,
    staringSec: s?.staringSec ?? null,
  }
}

const TITLE: Record<string, string> = {
  too_close: 'قريب من الشاشة',
  low_blink: 'رمش قليل',
  long_stare: 'تحديق طويل',
  eyes_tired: 'العين تعبانة',
}

/** «قريب من الشاشة · 22 سم · المسافة مش متعايرة» — the reason and the evidence, in one line each. */
export function receiptText(r: Receipt): { title: string; evidence: string } {
  const parts: string[] = []
  if (r.type === 'too_close' && r.distanceCm !== null) {
    parts.push(`${Math.round(r.distanceCm)} سم`)
    if (!r.calibrated) parts.push('المسافة مش متعايرة')
  }
  if ((r.type === 'low_blink' || r.type === 'eyes_tired') && r.rate !== null) {
    parts.push(`${count(Math.round(r.rate), W.blink)} في الدقيقة` + (r.baseline !== null ? ` (العادي ${Math.round(r.baseline)})` : ''))
  }
  if (r.type === 'long_stare' && r.staringSec !== null) parts.push(`${count(Math.round(r.staringSec), W.second)} من غير رمش`)
  if (r.confidence === 'not_sure' && r.type !== 'too_close') parts.push('لوكا مش متأكدة')
  return { title: TITLE[r.type] ?? r.type, evidence: parts.join(' · ') }
}

function readReceipts(): Receipt[] {
  try {
    const raw = JSON.parse(localStorage.getItem(RECEIPT_KEY) ?? '[]') as unknown
    return Array.isArray(raw) ? (raw.filter((r) => r && typeof r === 'object' && typeof (r as Receipt).t === 'number') as Receipt[]) : []
  } catch {
    return []
  }
}

let receipts: Receipt[] = typeof localStorage === 'undefined' ? [] : readReceipts()
const rListeners = new Set<() => void>()

export const receiptsStore = {
  /** today's receipts, newest first */
  today(now: number = Date.now()): Receipt[] {
    const d = localDate(now)
    return receipts.filter((r) => localDate(r.t) === d).sort((a, b) => b.t - a.t)
  },
  add(r: Receipt) {
    receiptsStore.merge([r])
  },
  /** Adds the ones not stored yet (by id). true = saved in localStorage (only then may the native side delete them). */
  merge(list: Receipt[]): boolean {
    receipts = mergeReceipts(receipts, list)
    let saved = false
    try {
      localStorage.setItem(RECEIPT_KEY, JSON.stringify(receipts))
      saved = true
    } catch {
      // storage blocked: this session only
    }
    rListeners.forEach((l) => l())
    return saved
  },
  all: () => receipts,
  subscribe(l: () => void) {
    rListeners.add(l)
    return () => {
      rListeners.delete(l)
    }
  },
}

export function useReceipts(): Receipt[] {
  return useSyncExternalStore(receiptsStore.subscribe, receiptsStore.all)
}
