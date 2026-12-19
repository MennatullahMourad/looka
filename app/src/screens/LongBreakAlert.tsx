// v2 long break (5 min, Menna 2026-11-28; rules in eye/longBreak.ts / LongBreak.kt): when it went too far,
// sleeping Looka and a 5-minute countdown. Opened from the `longBreak` nudge (eye/alertRouting.ts);
// ?seconds = what is left (it follows the child back into LOOKA). No PIN (Menna 2026-11-29: a child who learns
// the PIN would skip every break; 5 minutes is short enough to just wait).
// On Android over other apps it is the native overlay (OverlayState "long_break").
import { useEffect, useState } from 'react'
import { useLocation, useNavigate, useSearchParams } from 'react-router-dom'
import { DemoClose } from '../components/DemoClose.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Mascot, TimerRing } from '../components/ui.tsx'
import { LONG_BREAK } from '../eye/longBreak.ts'
import { LONG_BREAK_TEXT, REST_CONTINUE_LABEL, REST_WAIT_LABEL } from '../lib/alertContent.ts'
import { lineFor, pickVariant } from '../lib/alertLines.ts'
import { remainingSec } from '../lib/countdown.ts'
import { useProfile } from '../lib/profile.ts'
import { todayStats } from '../lib/todayStats.ts'
import { playVoice, stopVoice } from '../lib/voice.ts'

export default function LongBreakAlert() {
  const navigate = useNavigate()
  const { key: historyKey } = useLocation()
  const [params] = useSearchParams()
  const girl = useProfile().gender === 'girl'
  const pick = (t: { boy: string; girl: string }) => (girl ? t.girl : t.boy)
  const total = LONG_BREAK.seconds
  const n = Number(params.get('seconds'))
  const left0 = Number.isFinite(n) && n > 0 ? Math.min(total, n) : total

  const [endMs] = useState(() => Date.now() + left0 * 1000)
  const [nowMs, setNowMs] = useState(() => Date.now())
  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 250)
    return () => clearInterval(id)
  }, [])
  const left = remainingSec(endMs - total * 1000, nowMs, total)
  const done = left === 0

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
    <ScreenShell nav="none" background="night">
      <DemoClose onClose={finish} />
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: 4 }}>
        <div style={{ display: 'flex', justifyContent: 'center' }}>
          <Mascot pose="sleep" size={170} alt="لوكا نايمة" />
        </div>
        <div className="panel" style={{ background: 'rgba(255,255,255,0.95)' }}>
          <h1 style={{ fontSize: 22 }}>{pick(LONG_BREAK_TEXT.title)}</h1>
          <p style={{ fontSize: 17, fontWeight: 700, lineHeight: 1.6, textAlign: 'center', color: 'var(--text)' }}>{pick(LONG_BREAK_TEXT.body)}</p>
          <TimerRing remaining={left} total={total} size={150} />
          <p role="status" style={{ minHeight: 26, fontWeight: 700, color: 'var(--teal-text)' }}>{done ? lineFor(doneClip, girl) : ''}</p>
          <Button variant="purple" block disabled={!done} onClick={finish} style={{ minHeight: 54, fontSize: 20 }}>
            {done ? REST_CONTINUE_LABEL : pick(REST_WAIT_LABEL)}
          </Button>
        </div>
      </div>
    </ScreenShell>
  )
}
