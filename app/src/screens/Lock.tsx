// Transition lock (docs/IDEA.md Part 3; design board "Transition Assistant" + "Lock Screen"):
// at the study / sleep time the phone locks. First a 2-minute eye break (Looka with his clock),
// then the board's purple lock screen where the parent types the PIN.
// The PIN is verified locally by the LookaEye plugin (`unlock`); it is never stored or logged here.
import { useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { PinPad } from '../components/PinPad.tsx'
import type { LockState } from '../components/TransitionGate.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Icon3D, Mascot, TimerRing } from '../components/ui.tsx'
import { eye } from '../eye/client.ts'
import { remainingSec } from '../lib/countdown.ts'
import { createNativeLockWatch } from '../lib/nativeLock.ts'
import { transitionStore } from '../lib/transitionStore.ts'
import { starsStore } from '../lib/kingdoms.ts'
import { todayStats } from '../lib/todayStats.ts'
import { lineFor, pickVariant } from '../lib/alertLines.ts'
import { useG, useProfile } from '../lib/profile.ts'
import { playVoice, stopVoice } from '../lib/voice.ts'
import { lockoutText } from '../lib/pinRules.ts'
import { DemoClose } from '../components/DemoClose.tsx'

const BREAK_SECONDS = 120 // IDEA.md Part 3: 2-minute eye break

export default function Lock() {
  const navigate = useNavigate()
  // which transition locked the phone (set by TransitionGate); opened by hand = study preview
  const lock = (useLocation().state as Partial<LockState> | null)?.lock
  const kind = lock?.kind ?? 'study'
  const t = useG()
  const girl = useProfile().gender === 'girl'
  // one sentence per step, shown and spoken (Menna 2026-11-23): break_study has one, the others 4 variants
  const [breakClip] = useState(() => pickVariant(kind === 'sleep' ? 'break_sleep' : 'break_study'))
  const [lockClip] = useState(() => pickVariant(kind === 'sleep' ? 'lock_sleep' : 'lock_study'))
  const [step, setStep] = useState<'break' | 'pin'>('break')
  const [startMs] = useState(() => Date.now())
  const [nowMs, setNowMs] = useState(startMs)
  useEffect(() => {
    const id = setInterval(() => setNowMs(Date.now()), 250)
    return () => clearInterval(id)
  }, [])
  const left = remainingSec(startMs, nowMs, BREAK_SECONDS)
  // spoken too (decision 2026-11-21): the break, then the PIN step
  useEffect(() => {
    playVoice(step === 'break' ? breakClip : lockClip)
    return stopVoice
  }, [step, breakClip, lockClip])

  /** The transition is over (PIN here, or on the native overlay): same steps either way. */
  function leave() {
    if (lock) {
      transitionStore.markHandled(lock.at) // this transition is over
      starsStore.earn('transitionDone', `${lock.kind}:${lock.at}`) // eye break done + parent PIN
    }
    transitionStore.stopDemo()
    void eye.dim({ level: 0 })
    navigate('/home', { replace: true })
  }

  async function tryPin(pin: string) {
    const { unlocked, lockedForMs } = await eye.unlock({ pin })
    if (lockedForMs) return lockoutText(lockedForMs)
    if (!unlocked) return false
    leave()
    return true
  }

  // Android: the parent may type the PIN on the native lock overlay while LOOKA is in the background
  // (break + PIN happen there). When LOOKA comes back, ask the plugin and leave without a second PIN;
  // lib/nativeLock.ts holds the safety rule. Only for a lock from the transition, not a page opened by hand.
  const leaveRef = useRef(leave)
  useEffect(() => {
    leaveRef.current = leave
  })
  useEffect(() => {
    if (!lock || !eye.getLockState) return
    const watch = createNativeLockWatch(() => eye.getLockState!(), lock.at)
    let stopped = false
    const check = () => {
      void watch.check().then((r) => {
        if (r === 'unlocked' && !stopped) leaveRef.current()
      })
    }
    check() // on arrival: remember that the native lock is on
    const onVisible = () => {
      if (document.visibilityState === 'visible') check()
    }
    document.addEventListener('visibilitychange', onVisible)
    return () => {
      stopped = true
      document.removeEventListener('visibilitychange', onVisible)
    }
  }, [lock])

  if (step === 'break') {
    return (
      <ScreenShell nav="none">
        {/* demo: skip the 2-minute break to the PIN step (the lock itself still needs the PIN) */}
        <DemoClose onClose={() => setStep('pin')} />
        <h2 style={{ fontSize: 20, textAlign: 'center' }}>مساعد الانتقال</h2>
        <div style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          <div style={{ position: 'relative', display: 'flex', justifyContent: 'center', alignItems: 'flex-end', height: 236 }}>
            <span aria-hidden="true" style={{ position: 'absolute', bottom: 0, width: '78%', height: 46, borderRadius: '50%', background: 'radial-gradient(ellipse at 50% 30%, #fff6c9 0%, #f7e08c 70%)' }} />
            <span style={{ position: 'relative', zIndex: 1 }}>
              <Mascot pose="clock" size={176} alt="لوكا ماسكة ساعة" />
            </span>
          </div>
          <div className="panel" style={{ marginTop: -4, position: 'relative' }}>
            <h1>{kind === 'study' ? 'وقت راحة قبل المذاكرة!' : 'وقت راحة قبل النوم!'}</h1>
            <p className="muted" style={{ fontSize: 16, lineHeight: 1.6 }}>
              {lineFor(breakClip, girl)}
              <br />
              {t('بصّ من الشباك على أبعد حاجة لحد ما العدّاد يخلّص.', 'بصّي من الشباك على أبعد حاجة لحد ما العدّاد يخلّص.')}
            </p>
            <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'center', gap: 14, width: '100%' }}>
              <Icon3D name="bush" size={54} />
              <TimerRing remaining={left} total={BREAK_SECONDS} size={140} />
              <Icon3D name="bush" size={54} />
            </div>
            <Button variant="purple" block disabled={left > 0} onClick={() => {
                todayStats.breakDone()
                setStep('pin')
              }} style={{ minHeight: 54, fontSize: 20 }}>
              {left > 0 ? t('استنى شوية', 'استني شوية') : 'تمام!'}
            </Button>
          </div>
        </div>
      </ScreenShell>
    )
  }

  return (
    <ScreenShell nav="none" background="night">
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10, textAlign: 'center', paddingTop: 34 }}>
        <span style={{ display: 'grid', placeItems: 'center', width: 104, height: 104, borderRadius: '50%', background: 'rgba(255,255,255,0.16)', boxShadow: '0 0 0 10px rgba(255,255,255,0.06)' }}>
          <Icon3D name="lock" size={66} />
        </span>
        <h1 style={{ fontSize: 30, lineHeight: 1.2, marginTop: 8 }}>{kind === 'study' ? 'وقت المذاكرة!' : 'وقت النوم!'}</h1>
        <p style={{ color: 'var(--night-text)', fontSize: 16, lineHeight: 1.6 }}>
          {lineFor(lockClip, girl)}
        </p>
      </div>
      <div style={{ flex: 1 }} />
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 8 }}>
        <PinPad onComplete={tryPin} />
        {import.meta.env.DEV && (
          <p className="small" style={{ color: '#d9d2ff' }}>
            (وضع التجربة: الرقم اللي اتحط في الإعداد، أو <span className="num">000000</span>)
          </p>
        )}
      </div>
    </ScreenShell>
  )
}
