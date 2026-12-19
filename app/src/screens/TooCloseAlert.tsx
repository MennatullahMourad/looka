// "Too close" alert (design board: "Notification / Alert"): a white card over the dimmed screen,
// Looka on top, «إنت قريب أوي من الشاشة!», «ابعد شوية لورا», a purple "خد راحة" and a close ×.
// It closes by itself when the child moves back (`back_ok`, eye/alertRouting.ts).
// On Android the alert over OTHER apps is a native overlay (Part A); this screen is the in-app one.
import { useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Mascot } from '../components/ui.tsx'
import { REST_ALERT_PATHS } from '../eye/alertRouting.ts'
import { lineFor, pickVariant } from '../lib/alertLines.ts'
import { useG, useProfile } from '../lib/profile.ts'
import { playVoice, stopVoice } from '../lib/voice.ts'

export default function TooCloseAlert() {
  const navigate = useNavigate()
  const { key: historyKey } = useLocation()
  const t = useG()
  const girl = useProfile().gender === 'girl'
  const [clip] = useState(() => pickVariant('too_close')) // one of 4 sentences (Menna 2026-11-23)
  useEffect(() => {
    playVoice(clip) // spoken too (decision 2026-11-21); the screen shows the same sentence
    return stopVoice
  }, [clip])

  function close() {
    if (historyKey === 'default') navigate('/home', { replace: true })
    else navigate(-1)
  }

  return (
    <ScreenShell nav="none" background="overlay" center>
      <div className="panel" style={{ position: 'relative', paddingTop: 70, marginTop: 60 }}>
        <span style={{ position: 'absolute', top: -70 }}>
          <Mascot pose="surprised" size={140} alt="لوكا متفاجئة" />
        </span>
        <button type="button" aria-label="قفل" onClick={close} style={{ position: 'absolute', top: 14, insetInlineEnd: 14, border: 0, background: 'none', color: 'var(--blue-title)', cursor: 'pointer', padding: 6 }}>
          <Icon name="close" size={24} strokeWidth={2.6} />
        </button>
        <h1 style={{ fontSize: 22, lineHeight: 1.5 }}>{lineFor(clip, girl)}</h1>
        {/* "take a break": look far away for a short timed rest */}
        <Button variant="purple" block onClick={() => navigate(REST_ALERT_PATHS.long_stare, { replace: true })} style={{ minHeight: 54, fontSize: 20 }}>
          {t('خد راحة', 'خدي راحة')}
        </Button>
      </div>
    </ScreenShell>
  )
}
