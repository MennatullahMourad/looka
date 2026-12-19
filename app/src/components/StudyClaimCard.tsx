// The child's «ذاكرت» button (Menna 2026-11-28). Pick the subject, optionally type the lesson, send:
// the claim waits on the parent page (ParentDashboard). Stars come only when a parent says «أيوه».
import { useState } from 'react'
import { useG } from '../lib/profile.ts'
import { claimLabel, claimsStore, LESSON_MAX, SUBJECTS, useClaims } from '../lib/studyClaims.ts'
import { STAR_RULES } from '../lib/kingdoms.ts'
import { Button, Chip, Icon3D } from './ui.tsx'
import { localDate } from '../lib/todayStats.ts'


export function StudyClaimCard() {
  const t = useG()
  const claims = useClaims()
  const [open, setOpen] = useState(false)
  const [subject, setSubject] = useState<string | null>(null)
  const [lesson, setLesson] = useState('')
  // today only (local date): a new day starts with the question again (Menna 2026-11-28)
  const [today] = useState(() => localDate(Date.now()))
  const todays = claims.filter((c) => localDate(c.at) === today).sort((a, b) => a.at - b.at)

  function send() {
    if (!subject) return
    claimsStore.add(subject, lesson)
    setOpen(false)
    setSubject(null)
    setLesson('')
  }

  if (!open) {
    return (
      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10, background: 'rgba(255, 248, 232, 0.95)', border: '2px solid #ffe3a0' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <Icon3D name="books" size={48} />
          <p style={{ flex: 1, fontSize: 16, fontWeight: 800, color: 'var(--gold-text)' }}>{t('ذاكرت النهارده؟', 'ذاكرتي النهارده؟')}</p>
          <Button small onClick={() => setOpen(true)}>
            {todays.length ? '+ كمان' : 'أيوه، ذاكرت'}
          </Button>
        </div>
        {/* today's list (Menna 2026-11-28): each subject with its state */}
        {todays.length > 0 && (
          <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: 6 }}>
            {todays.map((c) => (
              <li key={c.id} style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '6px 10px', borderRadius: 12, background: 'rgba(255,255,255,0.8)' }}>
                <span style={{ flex: 1, fontWeight: 700 }}>{claimLabel(c)}</span>
                {c.status === 'confirmed' && <Chip tone="teal">✓ اتأكّد · {STAR_RULES.parentConfirmedStudy} ⭐</Chip>}
                {c.status === 'pending' && <Chip tone="yellow">مستني التأكيد</Chip>}
                {c.status === 'not_yet' && <Chip tone="pink">لسه</Chip>}
              </li>
            ))}
          </ul>
        )}
      </div>
    )
  }

  return (
    <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 12, background: 'rgba(255, 248, 232, 0.97)', border: '2px solid #ffe3a0' }}>
      <p style={{ fontSize: 17, fontWeight: 800, color: 'var(--gold-text)' }}>{t('ذاكرت إيه؟', 'ذاكرتي إيه؟')}</p>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
        {SUBJECTS.map((s) => (
          <button key={s} type="button" className="chipbtn" aria-pressed={subject === s} onClick={() => setSubject(s)}>
            {s}
          </button>
        ))}
      </div>
      <label className="field">
        {t('اسم الدرس (لو تحب)', 'اسم الدرس (لو تحبي)')}
        <input value={lesson} maxLength={LESSON_MAX} onChange={(e) => setLesson(e.target.value)} />
      </label>
      <div style={{ display: 'flex', gap: 10 }}>
        <Button style={{ flex: 1 }} disabled={!subject} onClick={send}>
          {t('ابعت لماما وبابا', 'ابعتي لماما وبابا')}
        </Button>
        <Button variant="plain" style={{ flex: 1 }} onClick={() => setOpen(false)}>
          رجوع
        </Button>
      </div>
    </div>
  )
}
