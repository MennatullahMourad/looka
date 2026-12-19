// Weekly parent report (Menna 2026-11-29; architecture v2: feedback + praise + a weekly report worked best in
// Hu et al. 2025). The last 7 days from the child phone's own summaries (todayStats history + today) and the
// study claims the parent confirmed. Praise first, then at most a few plain tips. Habits, not a diagnosis.
import type { DailySummary } from '../eye/types.ts'
import type { StudyClaim } from './studyClaims.ts'
import { count, W } from './arabicCount.ts'
import { localDate } from './todayStats.ts'

/** getDay() order: 0 = Sunday */
const DAY_NAMES = ['الحد', 'الاتنين', 'التلات', 'الأربع', 'الخميس', 'الجمعة', 'السبت']

export type WeekDay = { date: string; label: string; isToday: boolean; summary: DailySummary | null }

/** the 7 days ending today (oldest first); a day without data has summary null */
export function weekDays(nowMs: number, history: readonly DailySummary[], today: DailySummary): WeekDay[] {
  const byDate = new Map(history.map((d) => [d.date, d]))
  byDate.set(today.date, today)
  const out: WeekDay[] = []
  for (let i = 6; i >= 0; i--) {
    const d = new Date(nowMs)
    d.setHours(12, 0, 0, 0) // noon: no daylight-saving edge
    d.setDate(d.getDate() - i)
    const date = localDate(d.getTime())
    out.push({ date, label: DAY_NAMES[d.getDay()]!, isToday: i === 0, summary: byDate.get(date) ?? null })
  }
  return out
}

export type WeekTotals = {
  daysUsed: number // days with any screen time
  screenMin: number
  avgMin: number // per used day
  maxDayMin: number
  tooClose: number
  breaksDone: number
  breaksPlanned: number
  longestSessionMin: number
  stories: number
  studies: number // study claims the parent confirmed in these 7 days
}

export function weekTotals(days: readonly WeekDay[], claims: readonly StudyClaim[]): WeekTotals {
  const used = days.flatMap((d) => (d.summary && d.summary.screenMin > 0 ? [d.summary] : []))
  const all = days.flatMap((d) => (d.summary ? [d.summary] : []))
  const sum = (f: (s: DailySummary) => number) => all.reduce((a, s) => a + f(s), 0)
  const dates = new Set(days.map((d) => d.date))
  const screenMin = sum((s) => s.screenMin)
  return {
    daysUsed: used.length,
    screenMin,
    avgMin: used.length ? Math.round(screenMin / used.length) : 0,
    maxDayMin: Math.max(0, ...all.map((s) => s.screenMin)),
    tooClose: sum((s) => s.tooCloseAlerts),
    breaksDone: sum((s) => s.eyeBreaks.done),
    breaksPlanned: sum((s) => s.eyeBreaks.planned),
    longestSessionMin: Math.max(0, ...all.map((s) => s.longestSessionMin)),
    stories: sum((s) => s.storiesFinished),
    studies: claims.filter((c) => c.status === 'confirmed' && dates.has(localDate(c.at))).length,
  }
}

/** thresholds of the tips (first choices; plain habits, not medical limits) */
export const TIP_RULES = {
  highAvgMin: 120, // average screen minutes per used day
  manyTooClose: 10, // too-close alerts in the week
  longSessionMin: 60, // the longest continuous session
  fewBreaksRatio: 0.5, // breaks waited out / breaks shown
}

type G = (boy: string, girl: string, neutral: string) => string

/** For the parent's own phone, which does not know the child's gender: the third (neutral) wording. */
export const NEUTRAL: G = (_boy, _girl, neutral) => neutral
/** Turn a 2-form gender picker (profile g) into a G. */
export const gendered = (g: (boy: string, girl: string) => string): G => (boy, girl) => g(boy, girl)

/** what went well (the report starts with this) */
export function weekPraise(t: WeekTotals, g: G): string[] {
  const out: string[] = []
  if (t.breaksDone > 0) out.push(g(`خلّص ${count(t.breaksDone, W.rest)} للآخر`, `خلّصت ${count(t.breaksDone, W.rest)} للآخر`, `${count(t.breaksDone, W.rest)} خلصت للآخر`))
  if (t.studies > 0) out.push(g(`ذاكر ${count(t.studies, W.marra)} واتأكدتوا منها`, `ذاكرت ${count(t.studies, W.marra)} واتأكدتوا منها`, `مذاكرة اتأكدتوا منها ${count(t.studies, W.marra)}`))
  if (t.stories > 0) out.push(g(`خلّص ${count(t.stories, W.story)}`, `خلّصت ${count(t.stories, W.story)}`, `${count(t.stories, W.story)} خلصت`))
  return out
}

/** at most 3 tips, the most useful first; the outdoor tip when nothing else stands out */
export function weekTips(t: WeekTotals, g: G): string[] {
  const out: string[] = []
  if (t.tooClose >= TIP_RULES.manyTooClose)
    out.push(g('تنبيهات القرب كانت كتير. فكّروه يمسك الموبايل بعيد، قد دراعه تقريبًا.', 'تنبيهات القرب كانت كتير. فكّروها تمسك الموبايل بعيد، قد دراعها تقريبًا.', 'تنبيهات القرب كانت كتير. فكّروا طفلكم يمسك الموبايل بعيد، قد الدراع تقريبًا.'))
  if (t.avgMin >= TIP_RULES.highAvgMin)
    out.push(g('وقت الشاشة كان عالي. جرّبوا تتفقوا معاه على ميعاد ثابت كل يوم يقفل فيه الموبايل.', 'وقت الشاشة كان عالي. جرّبوا تتفقوا معاها على ميعاد ثابت كل يوم يقفل فيه الموبايل.', 'وقت الشاشة كان عالي. جرّبوا تتفقوا مع طفلكم على ميعاد ثابت كل يوم يقفل فيه الموبايل.'))
  if (t.longestSessionMin >= TIP_RULES.longSessionMin)
    out.push(`أطول مرة كانت ${count(t.longestSessionMin, W.minute)} ورا بعض. استراحة قصيرة كل نص ساعة بتفرق.`)
  if (t.breaksPlanned > 0 && t.breaksDone / t.breaksPlanned < TIP_RULES.fewBreaksRatio)
    out.push(g('استراحات كتير ما كمّلهاش. شجّعوه يستنى العدّاد للآخر، وامدحوه لما يعمل كده.', 'استراحات كتير ما كمّلتهاش. شجّعوها تستنى العدّاد للآخر، وامدحوها لما تعمل كده.', 'استراحات كتير ما كملتش. شجّعوا طفلكم يستنى العدّاد للآخر، وامدحوه لما يعمل كده.'))
  if (out.length === 0 && t.daysUsed > 0) out.push('اللعب برّه البيت مفيد للعين. حاولوا تزوّدوا وقت اللعب برّه شوية كل يوم.')
  return out.slice(0, 3)
}
