// Weekly parent report (Menna 2026-11-29): the last 7 days counted on this phone (todayStats history + today),
// with praise first and a few plain tips (lib/weekReport.ts). Replaces the sample-data page.
// The parent's own phone shows the same report from the synced `week` (ParentRemote, 2026-11-30).
import { useMemo, useState } from 'react'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { PageHead } from '../components/PageHead.tsx'
import { WeekReportView } from '../components/WeekReportView.tsx'
import { useClaims } from '../lib/studyClaims.ts'
import { displayName, g, useProfile } from '../lib/profile.ts'
import { todayStats, useTodayStats } from '../lib/todayStats.ts'
import { gendered, weekDays, weekPraise, weekTips, weekTotals } from '../lib/weekReport.ts'

/** «لـ» + a day name: «الحد» -> «للحد» */
function toDay(label: string): string {
  return label.startsWith('ال') ? `لل${label.slice(2)}` : `لـ${label}`
}

export default function ParentReports() {
  const today = useTodayStats()
  const claims = useClaims()
  const profile = useProfile()
  const gg = (boy: string, girl: string) => g(profile, boy, girl)
  const [openedAt] = useState(() => Date.now())
  const days = useMemo(() => weekDays(openedAt, todayStats.history(), today), [openedAt, today])
  const t = weekTotals(days, claims)
  const praise = weekPraise(t, gendered(gg))
  const tips = weekTips(t, gendered(gg))
  const name = displayName(profile)

  return (
    <ScreenShell nav="parent">
      <PageHead title="تقرير الأسبوع" fallback="/parent" />
      <p className="muted" style={{ marginTop: -8 }}>
        آخر 7 أيام من {days[0]!.label} {toDay(days[6]!.label)} · {name}
      </p>

      <WeekReportView days={days} t={t} praise={praise} tips={tips} name={name} praiseTitle={gg(`${name} عمل حاجات حلوة`, `${name} عملت حاجات حلوة`)} />
    </ScreenShell>
  )
}
