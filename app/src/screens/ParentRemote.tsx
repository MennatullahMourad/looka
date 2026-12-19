// PARENT phone after linking: today's summary from the child's phone (live) and the schedule with
// its two switches, which the parent may change (firestore.rules allow only those fields).
import { useEffect, useState } from 'react'
import { Navigate, useNavigate } from 'react-router-dom'
import { DaySummaryCard } from '../components/DaySummaryCard.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Card, Chip } from '../components/ui.tsx'
import { localDate } from '../lib/todayStats.ts'
import { link, useLinkRole } from '../services/link.ts'
import type { ChildDoc, RemoteSettings } from '../services/linking.ts'
import { count, W } from '../lib/arabicCount.ts'
import { WeekReportView } from '../components/WeekReportView.tsx'
import { NEUTRAL, weekDays, weekPraise, weekTips, weekTotals } from '../lib/weekReport.ts'
import type { DailySummary } from '../eye/types.ts'

/** No update from the child's phone for this long -> a warning (LOOKA stopped, was cleared or deleted?). */
export const STALE_MS = 24 * 60 * 60 * 1000

function ago(ms: number, now: number): string {
  const min = Math.max(0, Math.round((now - ms) / 60_000))
  if (min < 1) return 'دلوقتي'
  if (min < 60) return `من ${count(min, W.minute)}`
  const h = Math.round(min / 60)
  return h < 24 ? `من ${count(h, W.hour)}` : 'من أكتر من يوم'
}

export default function ParentRemote() {
  const navigate = useNavigate()
  const role = useLinkRole()
  const [doc, setDoc] = useState<ChildDoc | null | undefined>(undefined) // undefined = loading
  // the parent's unsaved edits; null = show what the child's phone has
  const [draft, setDraft] = useState<RemoteSettings | null>(null)
  const [status, setStatus] = useState('')
  const [now, setNow] = useState(() => Date.now())

  useEffect(() => link.watchChild(setDoc), [role])
  useEffect(() => {
    const id = setInterval(() => setNow(Date.now()), 30_000)
    return () => clearInterval(id)
  }, [])
  if (role?.role !== 'parent') return <Navigate to="/parent/link" replace />

  const shown = role.children.find((c) => c.uid === role.childUid)
  const current: RemoteSettings | null = draft ?? (doc ? { schedule: doc.schedule, studyOn: doc.studyOn, sleepOn: doc.sleepOn } : null)
  const edit = (change: Partial<RemoteSettings>) => {
    if (!current) return
    setDraft({ ...current, ...change })
    setStatus('')
  }

  async function save() {
    if (!draft) return
    setStatus('')
    try {
      await link.setSettings(draft)
      setDraft(null)
      setStatus('اتبعت لموبايل الطفل.')
    } catch {
      setStatus('ما اتبعتش. اتأكد من النت وجرّب تاني.')
    }
  }

  const today = doc?.today && doc.today.date === localDate(now) ? doc.today : null

  return (
    <ScreenShell nav="none">
      {role.children.length > 1 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }} role="tablist" aria-label="الأطفال">
          {role.children.map((c, i) => (
            <button
              key={c.uid}
              type="button"
              role="tab"
              className="chipbtn"
              aria-pressed={c.uid === role.childUid}
              aria-selected={c.uid === role.childUid}
              onClick={() => {
                setDraft(null)
                setStatus('')
                setDoc(undefined)
                link.selectChild(c.uid)
              }}
            >
              {c.name || `طفل ${i + 1}`}
            </button>
          ))}
        </div>
      )}
      <h1>{shown?.name ? `موبايل ${shown.name}` : 'موبايل طفلك'}</h1>

      {doc === undefined && <p className="muted">بنحمّل…</p>}
      {doc === null && (
        <Card>
          <p style={{ fontWeight: 700 }}>مش قادرين نقرا بيانات موبايل الطفل.</p>
          <p className="muted small">اتأكد من النت، أو اربط تاني.</p>
        </Card>
      )}

      {doc && current && (
        <>
          {now - doc.updatedAt > STALE_MS && (
            <Card style={{ background: 'rgba(255, 236, 236, 0.95)', border: '2px solid #f3b3b3' }}>
              <p style={{ fontWeight: 800, color: 'var(--red-text)' }}>لوكا ما بعتش تحديث من {ago(doc.updatedAt, now).replace('من ', '')}</p>
              <p className="small" style={{ lineHeight: 1.6 }}>
                اتأكد إن لوكا لسه شغالة على موبايل الطفل.
              </p>
            </Card>
          )}

          <DaySummaryCard
            summary={today}
            badge={<Chip tone="teal">{`آخر تحديث ${ago(doc.updatedAt, now)}`}</Chip>}
          />

          {doc.week && doc.week.length > 0 && <RemoteWeek week={doc.week} today={today} now={now} name={shown?.name || 'طفلك'} />}

          <Card style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <h2 style={{ fontSize: 19 }}>المواعيد</h2>
            {(
              [
                {
                  label: 'وقت المذاكرة',
                  time: current.schedule.studyAt,
                  setTime: (v: string) => edit({ schedule: { ...current.schedule, studyAt: v } }),
                  on: current.studyOn,
                  setOn: (v: boolean) => edit({ studyOn: v }),
                },
                {
                  label: 'وقت النوم',
                  time: current.schedule.sleepAt,
                  setTime: (v: string) => edit({ schedule: { ...current.schedule, sleepAt: v } }),
                  on: current.sleepOn,
                  setOn: (v: boolean) => edit({ sleepOn: v }),
                },
              ] as const
            ).map((row) => (
              <div key={row.label} style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <label className="field" style={{ flex: 1 }}>
                  {row.label}
                  <input
                    type="time"
                    value={row.time}
                    onChange={(e) => row.setTime(e.target.value)}
                  />
                </label>
                <button
                  type="button"
                  role="switch"
                  aria-checked={row.on}
                  aria-label={`${row.label}: ${row.on ? 'شغال' : 'مقفول'}`}
                  className="switch"
                  onClick={() => row.setOn(!row.on)}
                />
              </div>
            ))}
            <Button block onClick={() => void save()} disabled={!draft || !draft.schedule.studyAt || !draft.schedule.sleepAt}>
              ابعت المواعيد
            </Button>
            <p role="status" className="small" style={{ minHeight: 20, fontWeight: 700, color: 'var(--teal-text)' }}>
              {status}
            </p>
          </Card>
        </>
      )}

      <Button variant="outline" block onClick={() => navigate('/parent/link?add=1')}>
        ضيف موبايل طفل كمان
      </Button>

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        <h2 style={{ fontSize: 17 }}>عايز حماية أكتر؟</h2>
        <p className="small">استخدم Google Family Link مع لوكا عشان تتحكم في تطبيقات الطفل.</p>
      </Card>

      <Button
        variant="plain"
        block
        onClick={() => {
          link.removeChild(role.childUid)
          if (role.children.length <= 1) navigate('/parent/link', { replace: true })
        }}
      >
        {shown?.name ? `شيل موبايل ${shown.name} من هنا` : 'شيل موبايل الطفل ده من هنا'}
      </Button>
    </ScreenShell>
  )
}

/** The weekly report from the synced `week` (no study claims: they stay on the child's phone; no gender on
 *  this phone, so neutral words). */
function RemoteWeek({ week, today, now, name }: { week: DailySummary[]; today: DailySummary | null; now: number; name: string }) {
  const days = weekDays(now, week, today ?? { date: localDate(now), screenMin: 0, eyeBreaks: { done: 0, planned: 0 }, tooCloseAlerts: 0, longestSessionMin: 0, visualLoad: 'low', storiesFinished: 0 })
  const t = weekTotals(days, [])
  return (
    <>
      <h2 style={{ fontSize: 20, marginTop: 6 }}>تقرير الأسبوع</h2>
      <WeekReportView days={days} t={t} praise={weekPraise(t, NEUTRAL)} tips={weekTips(t, NEUTRAL)} name={name} praiseTitle="حاجات حلوة الأسبوع ده" showStudies={false} />
    </>
  )
}
