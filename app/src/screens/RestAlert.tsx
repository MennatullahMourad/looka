// Full-screen rest alert for `low_blink`, `long_stare` and `eyes_tired` (docs/IDEA.md Part 1:
// "full-screen alert + a rest timer, then the child returns"). One component, three kinds:
// the text, the timer length and the pose come from lib/alertContent.ts.
// On Android the alert over OTHER apps is a native overlay (Part A); this screen is for in-app
// use, the iPhone demo and design review. When it opens, see eye/alertRouting.ts.
import { useEffect, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { Button, Icon3D, Mascot, TimerRing } from '../components/ui.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import type { RestAlertKind } from '../eye/alertRouting.ts'
import {
  REST_CONTENT,
  REST_CONTINUE_LABEL,
  REST_WAIT_LABEL,
} from '../lib/alertContent.ts'
import { lineFor, pickVariant } from '../lib/alertLines.ts'
import { remainingSec } from '../lib/countdown.ts'
import { useProfile } from '../lib/profile.ts'
import { todayStats } from '../lib/todayStats.ts'
import { playVoice, stopVoice } from '../lib/voice.ts'
import { DemoClose } from '../components/DemoClose.tsx'

export default function RestAlert({ kind }: { kind: RestAlertKind }) {
  // key: when `eyes_tired` replaces a milder alert this is a NEW alert with its own fresh timer
  // (React would otherwise reuse the component and keep the old start time).
  return <RestAlertBody key={kind} kind={kind} />
}

function RestAlertBody({ kind }: { kind: RestAlertKind }) {
  const navigate = useNavigate()
  const { key: historyKey } = useLocation()
  const content = REST_CONTENT[kind]
  const girl = useProfile().gender === 'girl'
  const pick = (t: { boy: string; girl: string }) => (girl ? t.girl : t.boy)

  const [startMs] = useState(() => Date.now())
  const [nowMs, setNowMs] = useState(startMs)
  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 250)
    return () => clearInterval(id)
  }, [])

  const [clip] = useState(() => pickVariant(kind)) // one of 4 sentences, shown and spoken (Menna 2026-11-23)
  const [doneClip] = useState(() => pickVariant('rest_done'))
  const left = remainingSec(startMs, nowMs, content.seconds)
  const done = left === 0
  // Looka says the alert (a 6-year-old may not read it), and «خلّصنا» when the timer ends
  useEffect(() => {
    playVoice(clip)
    return stopVoice
  }, [clip])
  useEffect(() => {
    if (done) playVoice(doneClip)
  }, [done, doneClip])

  function finish() {
    if (done) todayStats.breakDone() // the child waited the rest out (parent summary: eye breaks)
    // 'default' = this page was the first one opened, so there is nothing to go back to
    if (historyKey === 'default') navigate('/home', { replace: true })
    else navigate(-1)
  }

  // Design board "Time to take a break!": Looka with his clock on a small hill, a white panel,
  // the yellow ring, the purple button (it works when the timer ends).
  return (
    <ScreenShell nav="none">
      <DemoClose onClose={finish} />
      <h2 style={{ fontSize: 20, textAlign: 'center' }}>استراحة عين</h2>
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
        <div style={{ position: 'relative', display: 'flex', justifyContent: 'center', alignItems: 'flex-end', height: 236 }}>
          <span aria-hidden="true" style={{ position: 'absolute', bottom: 0, width: '78%', height: 46, borderRadius: '50%', background: 'radial-gradient(ellipse at 50% 30%, #fff6c9 0%, #f7e08c 70%)', boxShadow: '0 6px 14px rgba(160,130,40,0.25)' }} />
          <span style={{ position: 'relative', zIndex: 1 }}>
            <Mascot pose="clock" size={176} alt="لوكا ماسكة ساعة" />
          </span>
        </div>
        <div className="panel" style={{ marginTop: -4, position: 'relative' }}>
          <h1>{pick(content.title)}</h1>
          <p className="muted" style={{ fontSize: 16, lineHeight: 1.6 }}>{lineFor(clip, girl)}</p>
          <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'center', gap: 14, width: '100%' }}>
            <Icon3D name="bush" size={54} />
            <TimerRing remaining={left} total={content.seconds} size={140} />
            <Icon3D name="bush" size={54} />
          </div>
          <p role="status" style={{ minHeight: 26, fontWeight: 700, color: 'var(--teal-text)' }}>
            {done ? lineFor(doneClip, girl) : ''}
          </p>
          <Button variant="purple" block disabled={!done} onClick={finish} style={{ minHeight: 54, fontSize: 20 }}>
            {done ? REST_CONTINUE_LABEL : pick(REST_WAIT_LABEL)}
          </Button>
        </div>
      </div>
    </ScreenShell>
  )
}
