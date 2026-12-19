// Mounted once inside the router (see App.tsx). Runs the transition assistant in the app:
// a gentle reminder bar while `warn`, a darkening layer while `dim`, and the lock at the time.
// It also sends the same commands to the LookaEye plugin (`setSchedule`, `dim`, `lock`), so on
// Android the native side can do it over other apps. Rules: src/lib/transition.ts.
import { useEffect, useRef } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { eye } from '../eye/client.ts'
import { formatClock } from '../lib/countdown.ts'
import { minutesLeft, reminderStage } from '../lib/transition.ts'
import { stageId } from '../lib/alertLines.ts'
import { playVoice } from '../lib/voice.ts'
import { KIND_TEXT, useTransition } from '../lib/useTransition.ts'
import { g, profileStore, useProfile } from '../lib/profile.ts'
import { count, W } from '../lib/arabicCount.ts'

/** Pages where the transition must not take over (parent mode, developer panel). */
const QUIET = ['/parent', '/dev', '/setup', '/welcome', '/privacy']
const isQuiet = (path: string) => QUIET.some((p) => path === p || path.startsWith(p + '/'))

export type LockState = { lock: { kind: 'study' | 'sleep'; at: number } }

export function TransitionGate() {
  const navigate = useNavigate()
  const { pathname } = useLocation()
  const { phase, store } = useTransition()
  const quiet = isQuiet(pathname)

  // keep the native side's schedule in sync. During the web demo the plugin keeps the REAL times:
  // the demo's fake clock exists only here, so a demo time sent to Android would lock later at that
  // time of the real day. The demo dims / locks through dim() / lock().
  const realSchedule = store.demo ? store.demo.savedSchedule : store.schedule
  const { studyOn, sleepOn } = useProfile() // the parent's switches (CONTRACT §5.9)
  useEffect(() => {
    void eye.setSchedule({ ...realSchedule, studyOn, sleepOn })
  }, [realSchedule, studyOn, sleepOn])

  // dim level -> plugin, only when it changes noticeably
  const level = phase.phase === 'dim' && !quiet ? phase.level : 0
  const sentLevel = useRef(0)
  useEffect(() => {
    if (Math.abs(level - sentLevel.current) >= 0.05 || (level === 0 && sentLevel.current !== 0)) {
      sentLevel.current = level
      void eye.dim({ level })
    }
  }, [level])

  // at the time: lock once per transition
  const lockedAt = useRef<number | null>(null)
  useEffect(() => {
    if (phase.phase !== 'due' || quiet || pathname === '/lock') return
    if (lockedAt.current !== phase.at) {
      lockedAt.current = phase.at
      void eye.lock({ reason: phase.kind })
    }
    const state: LockState = { lock: { kind: phase.kind, at: phase.at } }
    navigate('/lock', { replace: true, state })
  }, [phase, quiet, pathname, navigate])

  // spoken reminders at 30 / 15 / 10 / 5 minutes before, each once per transition (Menna 2026-11-23)
  const spoken = useRef(new Set<string>())
  const stage = (phase.phase === 'warn' || phase.phase === 'dim') && !quiet ? reminderStage(phase.msLeft) : null
  const stageKey = stage && (phase.phase === 'warn' || phase.phase === 'dim') ? `${phase.kind}:${phase.at}:${stage}` : null
  useEffect(() => {
    if (!stageKey || spoken.current.has(stageKey) || stage === null) return
    spoken.current.add(stageKey)
    if (phase.phase === 'warn' || phase.phase === 'dim') playVoice(stageId(phase.kind, stage))
  }, [stageKey, stage, phase])

  const showBar =
    !quiet && pathname !== '/lock' && pathname !== '/' && pathname !== '/transition' &&
    (phase.phase === 'warn' || phase.phase === 'dim')
  // make room at the top of the page for the reminder bar
  useEffect(() => {
    document.body.classList.toggle('has-transition-bar', showBar)
  }, [showBar])

  if (quiet || pathname === '/lock' || pathname === '/') return null
  if (phase.phase !== 'warn' && phase.phase !== 'dim') return null

  const text = KIND_TEXT[phase.kind]
  return (
    <>
      {phase.phase === 'dim' && (
        <div
          aria-hidden="true"
          style={{ position: 'fixed', inset: 0, background: `rgba(30, 24, 80, ${phase.level})`, pointerEvents: 'none', zIndex: 40, transition: 'background 0.5s linear' }}
        />
      )}
      {showBar && (
        <Link
          to="/transition"
          role="status"
          className="tap"
          style={{
            position: 'fixed',
            top: 'calc(10px + env(safe-area-inset-top))',
            insetInline: 14,
            maxWidth: 532,
            margin: '0 auto',
            zIndex: 45,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            padding: '8px 14px',
            borderRadius: 18,
            background: phase.phase === 'dim' ? 'var(--purple-dark)' : 'rgba(238, 232, 255, 0.95)',
            color: phase.phase === 'dim' ? '#FFF9EC' : 'var(--purple-text)',
            boxShadow: 'var(--shadow-float)',
            textDecoration: 'none',
            fontSize: 14,
            fontWeight: 700,
          }}
        >
          <span>
            {phase.phase === 'warn'
              ? `فاضل ${count(minutesLeft(phase.msLeft), W.minute)} على ${text.name}، ${g(profileStore.get(), 'خلّص', 'خلّصي')} اللي في إيدك`
              : `${text.soon}`}
          </span>
          {phase.phase === 'dim' && <span className="num">{formatClock(Math.ceil(phase.msLeft / 1000))}</span>}
          {store.demo && <span className="small" style={{ opacity: 0.8 }}>تجربة</span>}
        </Link>
      )}
    </>
  )
}
