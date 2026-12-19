// T5 break (Menna 2026-11-28): after too many too_close alerts, or a full-screen alert ignored for 10 s,
// one 2-minute break with an activity away from the screen (eye/alertPolicy.ts) instead of more alerts.
// /alert/break?activity=<0..4>; texts in lib/alertContent.ts. On Android over other apps: the native overlay.
import { useEffect, useState } from 'react'
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Icon3D, Mascot, TimerRing } from '../components/ui.tsx'
import { POLICY } from '../eye/alertPolicy.ts'
import { BREAK_ACTIVITIES, BREAK_TITLE, REST_CONTINUE_LABEL, REST_WAIT_LABEL } from '../lib/alertContent.ts'
import { lineFor, pickVariant } from '../lib/alertLines.ts'
import { remainingSec } from '../lib/countdown.ts'
import { useProfile } from '../lib/profile.ts'
import { todayStats } from '../lib/todayStats.ts'
import { playVoice, stopVoice } from '../lib/voice.ts'
import { DemoClose } from '../components/DemoClose.tsx'

export default function BreakAlert() {
  const navigate = useNavigate()
  const { key: historyKey } = useLocation()
  const [params] = useSearchParams()
  const girl = useProfile().gender === 'girl'
  const pick = (t: { boy: string; girl: string }) => (girl ? t.girl : t.boy)
  const n = Number(params.get('activity'))
  const activity = BREAK_ACTIVITIES[Number.isInteger(n) && n >= 0 && n < BREAK_ACTIVITIES.length ? n : 0]!
  const total = POLICY.breakSeconds

  const [startMs] = useState(() => Date.now())
  const [nowMs, setNowMs] = useState(startMs)
  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 250)
    return () => clearInterval(id)
  }, [])
  const left = remainingSec(startMs, nowMs, total)
  const done = left === 0

  // spoken: a rest sentence now (the activity lines are not recorded yet), «خلّصنا» at the end
  const [doneClip] = useState(() => pickVariant('rest_done'))
  useEffect(() => {
    playVoice(pickVariant('eyes_tired'))
    return stopVoice
  }, [])
  useEffect(() => {
    if (done) playVoice(doneClip)
  }, [done, doneClip])

  function finish() {
    todayStats.breakDone()
    if (historyKey === 'default') navigate('/home', { replace: true })
    else navigate(-1)
  }

  return (
    <ScreenShell nav="none">
      <DemoClose onClose={finish} />
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: 4 }}>
        <div style={{ display: 'flex', justifyContent: 'center' }}>
          <Mascot pose="clock" size={170} alt="لوكا ماسكة ساعة" />
        </div>
        <div className="panel">
          <h1>{pick(BREAK_TITLE)}</h1>
          <p style={{ fontSize: 18, fontWeight: 700, lineHeight: 1.6, textAlign: 'center' }}>{pick(activity)}</p>
          <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'center', gap: 14, width: '100%' }}>
            <Icon3D name="bush" size={54} />
            <TimerRing remaining={left} total={total} size={140} />
            <Icon3D name="bush" size={54} />
          </div>
          <p role="status" style={{ minHeight: 26, fontWeight: 700, color: 'var(--teal-text)' }}>{done ? lineFor(doneClip, girl) : ''}</p>
          <Button variant="purple" block disabled={!done} onClick={finish} style={{ minHeight: 54, fontSize: 20 }}>
            {done ? REST_CONTINUE_LABEL : pick(REST_WAIT_LABEL)}
          </Button>
        </div>
      </div>
    </ScreenShell>
  )
}
