// Transition screen for the CHILD (docs/IDEA.md Part 3). While a transition is coming it shows the
// countdown; otherwise the child's study / sleep times and what will happen (read only).
// The parent sets the times and runs the 30x demo in parent settings (moved there 2026-11-21).
// The lock itself is opened by components/TransitionGate.tsx at the time.
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Mascot } from '../components/ui.tsx'
import { formatClock } from '../lib/countdown.ts'
import { formatHHmm12 } from '../lib/transition.ts'
import { useG, useProfile } from '../lib/profile.ts'
import { KIND_TEXT, useTransition } from '../lib/useTransition.ts'

export default function Transition() {
  const { phase, store } = useTransition(250)
  const t = useG()
  const { studyOn, sleepOn } = useProfile()

  if (phase.phase === 'warn' || phase.phase === 'dim') {
    const text = KIND_TEXT[phase.kind]
    return (
      <ScreenShell nav="none" background="night" center>
        <Mascot pose="clock" size={190} alt="لوكا ماسكة ساعة" />
        <h1>{text.soon}</h1>
        <p className="num" style={{ fontSize: 56, color: 'var(--yellow)' }}>
          {formatClock(Math.ceil(phase.msLeft / 1000))}
        </p>
        <p style={{ color: 'var(--night-text)' }}>
          {phase.phase === 'warn'
            ? 'خلّص اللي في إيدك براحتك. لما الوقت يقرب الشاشة هتغمق شوية شوية.'
            : 'الشاشة بتغمق عشان عينك تستعد. يلا نقفل اللي في إيدنا.'}
        </p>
        {store.demo && <DemoNote />}
      </ScreenShell>
    )
  }

  // Idle: what the CHILD sees — when study / sleep time is and what will happen, so it is no surprise.
  // The settings and the demo are for the parent (parent settings), not here (Menna 2026-11-21).
  const kinds = (['study', 'sleep'] as const).filter((k) => (k === 'study' ? studyOn : sleepOn))
  return (
    <ScreenShell>
      <h1>مواعيدك</h1>
      <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 10, alignItems: 'center' }}>
        <Mascot pose="clock" size={120} alt="لوكا ماسكة ساعة" />
        {kinds.length === 0 && <p className="muted">مفيش مواعيد النهارده.</p>}
        {kinds.map((kind) => (
          <div key={kind} className="row" style={{ width: '100%', background: 'var(--mint)', borderRadius: 16, padding: '8px 12px' }}>
            <p style={{ fontWeight: 700 }}>{KIND_TEXT[kind].name}</p>
            <p className="num" style={{ fontSize: 18, color: 'var(--blue-title)' }}>
              {formatHHmm12(kind === 'study' ? store.schedule.studyAt : store.schedule.sleepAt)}
            </p>
          </div>
        ))}
        <p className="muted" style={{ lineHeight: 1.6, textAlign: 'center' }}>
          {t(
            'لوكا هتفكّرك قبلها، وفي الميعاد نرتاح دقيقتين.',
            'لوكا هتفكّرِك قبلها، وفي الميعاد نرتاح دقيقتين.',
          )}
        </p>
        {phase.phase === 'due' && <p style={{ fontWeight: 800, color: 'var(--blue-title)' }}>الوقت جه، بنقفل دلوقتي…</p>}
      </div>
    </ScreenShell>
  )
}

function DemoNote() {
  return (
    <p className="small" style={{ color: '#aeb7de' }}>
      وضع التجربة: الوقت أسرع 30 مرة
    </p>
  )
}
