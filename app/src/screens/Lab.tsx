// «التجارب» (Menna 2026-11-28): everything for showing and testing LOOKA, on its own screen behind the PIN
// (routes.tsx: ParentGate). Opened from «المزيد» and from parent settings.
import { useNavigate } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { SignalLogCard } from '../components/SignalLogCard.tsx'
import { Button, Card, Icon3D } from '../components/ui.tsx'
import { BREAK_PATH, REST_ALERT_PATHS } from '../eye/alertRouting.ts'
import { demoMode, useDemoMode } from '../lib/demoMode.ts'
import { transitionStore } from '../lib/transitionStore.ts'

const SCREENS: { to: string; icon: string; label: string }[] = [
  { to: '/alert/too-close', icon: 'shield', label: 'قريب من الشاشة' },
  { to: REST_ALERT_PATHS.low_blink, icon: 'cloud', label: 'الرمش القليل' },
  { to: REST_ALERT_PATHS.long_stare, icon: 'bird', label: 'التحديق الطويل' },
  { to: REST_ALERT_PATHS.eyes_tired, icon: 'moon', label: 'العين تعبانة' },
  { to: `${BREAK_PATH}?activity=0`, icon: 'flower', label: 'استراحة دقيقتين' },
  { to: '/transition', icon: 'books', label: 'الانتقال' },
  { to: '/reward', icon: 'chest', label: 'المكافأة' },
  { to: '/audio', icon: 'btn-play', label: 'الصوت بس' },
  { to: '/alert/long-break?reason=continuous&seconds=300', icon: 'lock', label: 'استراحة 5 دقايق' },
]

export default function Lab() {
  const navigate = useNavigate()
  const demoOn = useDemoMode()
  return (
    <ScreenShell nav="none" background="parent">
      <div className="pagehead" style={{ gridTemplateColumns: 'var(--tap) 1fr' }}>
        <button type="button" className="imgbtn" aria-label="رجوع" onClick={() => navigate(-1)} style={{ color: 'var(--blue-title)' }}>
          <Icon name="back" size={26} strokeWidth={2.6} />
        </button>
        <h1 style={{ textAlign: 'start' }}>التجارب والعرض</h1>
      </div>

      <Card style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <Icon3D name="star" size={44} />
        <div style={{ flex: 1 }}>
          <p style={{ fontWeight: 800 }}>وضع العرض</p>
          <p className="muted small">زرار ✕ يقفل أي استراحة قبل ما وقتها يخلص.</p>
        </div>
        <button type="button" role="switch" aria-checked={demoOn} aria-label="وضع العرض" className="switch" onClick={() => demoMode.set(!demoOn)} />
      </Card>

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)' }}>جرّب الانتقال بسرعة</h2>
        <p className="muted small">التذكير، والتغميق، والقفل في أقل من دقيقة.</p>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
          <button type="button" className="feature feature--peach tap" style={{ minHeight: 110 }} onClick={() => { transitionStore.startDemo('study'); navigate('/home') }}>
            <Icon3D name="books" size={56} />
            انتقال المذاكرة
          </button>
          <button type="button" className="feature feature--lilac tap" style={{ minHeight: 110 }} onClick={() => { transitionStore.startDemo('sleep'); navigate('/home') }}>
            <Icon3D name="moon" size={56} />
            انتقال النوم
          </button>
        </div>
      </Card>

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)' }}>الشاشات</h2>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(0, 1fr))', gap: 8 }}>
          {SCREENS.map((s) => (
            <button
              key={s.to}
              type="button"
              className="tap"
              onClick={() => navigate(s.to)}
              style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4, padding: '10px 4px', borderRadius: 16, border: '1.5px solid var(--border)', background: 'var(--card-solid)', color: 'var(--text)', fontWeight: 700, fontSize: 13, lineHeight: 1.3, cursor: 'pointer' }}
            >
              <Icon3D name={s.icon} size={40} />
              {s.label}
            </button>
          ))}
        </div>
      </Card>

      <SignalLogCard />

      {import.meta.env.DEV && (
        <Button variant="plain" onClick={() => navigate('/dev/eye')}>
          لوحة محاكي العين (للمطوّرين)
        </Button>
      )}
    </ScreenShell>
  )
}
