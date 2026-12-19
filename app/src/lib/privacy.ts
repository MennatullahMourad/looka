// Privacy consent at first launch (future-work item, Menna 2026-11-28: "like other apps").
// The parent reads what LOOKA does with the camera and the numbers, and agrees once before the setup.
// Bump PRIVACY_VERSION when the text changes in a way that needs a new OK.
import { useSyncExternalStore } from 'react'

export const PRIVACY_VERSION = 1
const KEY = 'looka.privacy.v1'

type Stored = { version: number; at: number }

function read(): Stored | null {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? 'null') as Stored | null
    return v && typeof v.version === 'number' && typeof v.at === 'number' ? v : null
  } catch {
    return null
  }
}

let current: Stored | null = typeof localStorage === 'undefined' ? null : read()
const listeners = new Set<() => void>()

export const privacy = {
  accepted: () => current !== null && current.version >= PRIVACY_VERSION,
  acceptedAt: () => current?.at ?? null,
  accept(now: number = Date.now()) {
    current = { version: PRIVACY_VERSION, at: now }
    try {
      localStorage.setItem(KEY, JSON.stringify(current))
    } catch {
      // storage blocked: asked again next time
    }
    listeners.forEach((l) => l())
  },
  subscribe(l: () => void) {
    listeners.add(l)
    return () => {
      listeners.delete(l)
    }
  },
}

export function usePrivacyAccepted(): boolean {
  return useSyncExternalStore(privacy.subscribe, privacy.accepted)
}

/** What LOOKA does, in the parent's words. Each point must stay TRUE for the code (check before editing).
 *  The "not a medical device" line is NOT here: Menna 2026-11-28 wants it only once, in «المزيد» → «عن لوكا». */
export const PRIVACY_POINTS: { icon: string; title: string; text: string }[] = [
  {
    icon: 'shield',
    title: 'الكاميرا بتشتغل على الموبايل بس',
    text: 'لوكا بتبص على العين عشان تحسب المسافة والرمش، والصورة بتتمسح على طول. مفيش صورة ولا فيديو بيتحفظ أو يتبعت لأي حد، ولا حتى لينا.',
  },
  {
    icon: 'chest',
    title: 'اللي بيتحفظ أرقام بس',
    text: 'دقايق الاستخدام، والاستراحات، والتنبيهات وسببها. بتفضل على موبايل الطفل.',
  },
  {
    icon: 'cloud',
    title: 'لو ربطتوا موبايل الأهل',
    text: 'ملخص اليوم بالأرقام والمواعيد بس بيروح لموبايلكم. اسم الطفل بيفضل على موبايلكم إنتو، مش بيتبعت.',
  },
  {
    icon: 'flower',
    title: '«تحسين دقة لوكا» مقفول من الأول',
    text: 'لو فتحتوه، لوكا بتحفظ أرقام القياس على الموبايل عشان تفهم طفلكم أكتر. مفيش صور، والأرقام مش بتخرج من الموبايل.',
  },
  {
    icon: 'books',
    title: 'إنتو اللي بتتحكموا',
    text: 'في أي وقت تقدروا تقفلوا إذن الكاميرا من إعدادات الموبايل، أو تشيلوا ربط الموبايلات، أو تمسحوا كل حاجة بمسح بيانات التطبيق.',
  },
]
