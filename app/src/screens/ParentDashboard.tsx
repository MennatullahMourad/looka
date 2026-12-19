// Parent view (design board: "Parent Dashboard"): child profile card, today's summary (CONTRACT §4,
// counted on this phone by lib/todayStats.ts), the schedule with on / off switches, and below it the
// study claims the child sent with «ذاكرت» (lib/studyClaims.ts), in the child's gender. With the web mock eye the numbers come from the mock.
// A linked parent phone sees the same summary through Firebase (screens/ParentRemote.tsx).
import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Card, Chip, Mascot } from '../components/ui.tsx'
import { DaySummaryCard } from '../components/DaySummaryCard.tsx'
import { ConfidenceCard, ReceiptsCard } from '../components/ConfidenceCards.tsx'
import { mockEye } from '../eye/client.ts'
import { STAR_RULES, starsStore } from '../lib/kingdoms.ts'
import { localDate, useTodayStats } from '../lib/todayStats.ts'
import { useLinkRole } from '../services/link.ts'
import { claimLabel, claimsStore, pendingClaims, useClaims } from '../lib/studyClaims.ts'
import { displayName, g, profileStore, useProfile } from '../lib/profile.ts'
import { formatHHmm12 } from '../lib/transition.ts'
import { useTransitionStore } from '../lib/transitionStore.ts'

export default function ParentDashboard() {
  const navigate = useNavigate()
  const today = useTodayStats()
  const linked = useLinkRole()?.role === 'child'
  const profile = useProfile()
  const child = displayName(profile)
  const { schedule, demo } = useTransitionStore()
  const real = demo ? demo.savedSchedule : schedule
  const claims = useClaims()
  const pending = pendingClaims(claims)
  const [todayDate] = useState(() => localDate(Date.now()))
  const confirmedToday = claims.filter((c) => c.status === 'confirmed' && localDate(c.at) === todayDate)

  return (
    <ScreenShell nav="parent">
      <div className="pagehead" style={{ gridTemplateColumns: 'var(--tap) 1fr' }}>
        <button type="button" className="imgbtn" aria-label="رجوع لصفحة الطفل" onClick={() => navigate('/home')} style={{ color: 'var(--blue-title)' }}>
          <Icon name="back" size={26} strokeWidth={2.6} />
        </button>
        <h1 style={{ textAlign: 'start' }}>حساب الأهل</h1>
      </div>

      <Card style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <span style={{ width: 58, height: 58, borderRadius: '50%', background: '#e6f4ff', border: '3px solid #fff', boxShadow: 'var(--shadow-card)', display: 'grid', placeItems: 'center', overflow: 'hidden' }}>
          <Mascot pose="front" size={50} alt="" />
        </span>
        <div style={{ flex: 1 }}>
          <p className="muted small" style={{ fontWeight: 700 }}>ملف الطفل</p>
          <p style={{ fontSize: 20, fontWeight: 800, color: 'var(--blue-title)' }}>{child}</p>
        </div>
        <span className="chip" style={{ alignSelf: 'center' }}>{linked ? 'مربوط بموبايل الأهل' : 'على الموبايل ده'}</span>
      </Card>

      <ConfidenceCard />
      <DaySummaryCard summary={today} badge={mockEye !== null ? <Chip tone="purple">عين تجريبية</Chip> : undefined} />
      <ReceiptsCard />

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div className="row">
          <h2 style={{ fontSize: 19 }}>المواعيد</h2>
          <Link to="/parent/settings" className="btn btn--outline btn--small">
            تعديل
          </Link>
        </div>
        {(
          [
            { key: 'studyOn', label: 'وقت المذاكرة', time: real.studyAt, icon: 'book', bg: 'var(--tile-lilac)', color: 'var(--purple-text)', on: profile.studyOn },
            { key: 'sleepOn', label: 'وقت النوم', time: real.sleepAt, icon: 'bell', bg: 'var(--tile-peach)', color: 'var(--orange-text)', on: profile.sleepOn },
          ] as const
        ).map((row) => (
          <div key={row.key} style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '10px 12px', borderRadius: 18, background: '#fff', boxShadow: '0 3px 10px rgba(40,90,160,0.08)' }}>
            <span style={{ width: 44, height: 44, borderRadius: 14, background: row.bg, color: row.color, display: 'grid', placeItems: 'center' }}>
              <Icon name={row.icon} size={22} strokeWidth={2.4} />
            </span>
            <div style={{ flex: 1 }}>
              <p style={{ fontWeight: 800 }}>{row.label}</p>
              <p className="num muted" style={{ fontSize: 15, textAlign: 'start' }}>
                {formatHHmm12(row.time)}
              </p>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={row.on}
              aria-label={`${row.label}: ${row.on ? 'شغال' : 'مقفول'}`}
              className="switch"
              onClick={() => profileStore.update({ [row.key]: !row.on })}
            />
          </div>
        ))}
      </Card>

      {/* study claims (Menna 2026-11-28: cleaner card): what is waiting, then what was confirmed today */}
      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <h2 style={{ flex: 1, fontSize: 18, color: 'var(--text)' }}>مذاكرة {child}</h2>
          {pending.length > 0 && <Chip tone="yellow">{pending.length} مستني تأكيدك</Chip>}
        </div>
        {pending.length === 0 && confirmedToday.length === 0 && (
          <p className="muted">مفيش حاجة مستنية تأكيدك دلوقتي.</p>
        )}
        {pending.map((c) => (
          <div key={c.id} style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '10px 12px', borderRadius: 16, background: 'rgba(255, 248, 232, 0.95)', border: '1.5px solid #ffe3a0' }}>
            <div style={{ flex: 1 }}>
              <p style={{ fontWeight: 800 }}>{claimLabel(c)}</p>
              <p className="small muted">{g(profile, 'بيقول إنه ذاكر', 'بتقول إنها ذاكرت')} · {timeText(c.at)}</p>
            </div>
            <Button
              small
              onClick={() => {
                claimsStore.answer(c.id, 'confirmed')
                starsStore.earn('parentConfirmedStudy', c.id)
              }}
            >
              ✓ أيوه
            </Button>
            <Button small variant="plain" onClick={() => claimsStore.answer(c.id, 'not_yet')}>
              لسه
            </Button>
          </div>
        ))}
        {confirmedToday.length > 0 && (
          <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: 4 }}>
            {confirmedToday.map((c) => (
              <li key={c.id} className="small" style={{ display: 'flex', gap: 8, color: 'var(--teal-text)', fontWeight: 700 }}>
                <span style={{ flex: 1 }}>✓ {claimLabel(c)}</span>
                <span>+{STAR_RULES.parentConfirmedStudy} ⭐</span>
              </li>
            ))}
          </ul>
        )}
      </Card>
    </ScreenShell>
  )
}

/** «7:30 م» for a claim's time. */
function timeText(ms: number): string {
  const d = new Date(ms)
  return formatHHmm12(`${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`)
}
