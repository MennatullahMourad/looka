// «الخصوصية»: first launch (before the setup, the parent agrees once) and later from «المزيد» to read again.
// ?next=/setup -> the agree button continues there; without it the page is read-only with a back button.
import { useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Card, Icon3D, Mascot } from '../components/ui.tsx'
import { PRIVACY_POINTS, privacy, usePrivacyAccepted } from '../lib/privacy.ts'

export default function Privacy() {
  const navigate = useNavigate()
  const [params] = useSearchParams()
  const next = params.get('next')
  const accepted = usePrivacyAccepted()
  const [checked, setChecked] = useState(false)
  const asking = next !== null

  return (
    <ScreenShell nav="none">
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        {!asking && (
          <button type="button" className="imgbtn" aria-label="رجوع" onClick={() => navigate(-1)} style={{ color: 'var(--blue-title)' }}>
            <Icon name="back" size={26} strokeWidth={2.6} />
          </button>
        )}
        <h1 style={{ flex: 1 }}>الخصوصية</h1>
        <Mascot pose="wave" size={64} alt="" />
      </div>
      <p style={{ marginTop: -6, fontWeight: 700, color: 'var(--blue-title)' }}>
        {asking ? 'قبل ما نبدأ، دي الحاجات اللي لازم تعرفوها يا أهل.' : 'إزاي لوكا بتحافظ على خصوصية طفلكم.'}
      </p>

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 4, padding: '8px 14px' }}>
        {PRIVACY_POINTS.map((p, i) => (
          <div key={p.title} style={{ display: 'flex', gap: 12, alignItems: 'flex-start', padding: '10px 0', borderTop: i ? '1px solid var(--border)' : 0 }}>
            <Icon3D name={p.icon} size={38} />
            <div style={{ flex: 1 }}>
              <p style={{ fontWeight: 800, fontSize: 16 }}>{p.title}</p>
              <p className="small muted" style={{ lineHeight: 1.65, fontSize: 14 }}>{p.text}</p>
            </div>
          </div>
        ))}
      </Card>

      {asking ? (
        <Card style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <label style={{ display: 'flex', gap: 10, alignItems: 'center', minHeight: 44, cursor: 'pointer', fontWeight: 700 }}>
            <input type="checkbox" checked={checked} onChange={(e) => setChecked(e.target.checked)} style={{ width: 22, height: 22 }} />
            قريت الكلام ده، وأنا ولي أمر الطفل وموافق
          </label>
          <Button
            block
            disabled={!checked}
            onClick={() => {
              privacy.accept()
              navigate(next, { replace: true })
            }}
            style={{ minHeight: 54, fontSize: 19 }}
          >
            موافق، يلا نكمّل
          </Button>
        </Card>
      ) : (
        accepted && <p className="small muted" style={{ textAlign: 'center' }}>وافقتوا على الكلام ده قبل كده.</p>
      )}
    </ScreenShell>
  )
}
