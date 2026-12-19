// OWNER: Shaimaa (face-in-circle distance calibration screen). Built by Menna's session 2026-11-21
// (Menna asked to finish Shaimaa's missing parts); Shaimaa can change anything here.
// The parent holds the phone at a KNOWN distance from the child's eyes (a ruler, 30-50 cm), the child
// looks at Looka in the circle, and eye.calibrate({ knownDistanceCm }) measures the child's own iris
// size (ml/distance: scale = median iris px x known distance). After that the distance uses the child's
// iris instead of the 1.17 cm adult average. The camera picture is never shown or saved: the circle is
// only a guide, the face check comes from eyeState (reliable / reason).
import { useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { PageHead } from '../components/PageHead.tsx'
import { Button, Card, Mascot } from '../components/ui.tsx'
import { eye } from '../eye/client.ts'
import { calibration, isCalibrated, useCalibrated } from '../eye/confidence.ts'
import { useEyeState } from '../eye/useEye.ts'
import { REASON_TEXT } from '../lib/eyeText.ts'
import { useG } from '../lib/profile.ts'

const DISTANCES = [30, 40, 50] as const

/** CONTRACT §5.3 error codes, for the parent. */
const CALIBRATE_ERROR: Record<string, string> = {
  bad_distance: 'المسافة لازم تكون بين 20 و60 سم.',
  not_reliable: 'الكاميرا ما شافتش العينين كويس في أول 5 ثواني.',
  not_enough_samples: 'الكاميرا شافت العينين وقت قليل.',
  timeout: 'القياس خد وقت أكتر من اللازم.',
  not_running: 'خدمة العين مش شغالة.',
  replaced: 'بدأ قياس جديد قبل ما ده يخلص.',
}
type Step = 'intro' | 'measure' | 'done' | 'failed'

export default function Calibration() {
  const t = useG()
  const navigate = useNavigate()
  const fromSetup = useSearchParams()[0].get('from') === 'setup' // first-time setup: back = home, not the setup page
  const state = useEyeState()
  const [step, setStep] = useState<Step>('intro')
  const [cm, setCm] = useState<number>(40)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [redo, setRedo] = useState(false) // «معايرة من جديد»: skip the saved-calibration card for this visit
  const [cleared, setCleared] = useState(false) // the plugin's flag lags one tick behind after a clear
  const faceOk = state?.reliable === true
  const calibratedNow = isCalibrated(state, useCalibrated()) && !cleared

  /** Between children: remove the saved calibration (native + web flag); distance goes back to automatic. */
  async function clearSaved() {
    setBusy(true)
    setError('')
    try {
      if (typeof eye.clearCalibration !== 'function') throw new Error('النسخة دي مش بتدعم مسح المعايرة')
      await eye.clearCalibration()
      calibration.set(false)
      setCleared(true)
      setRedo(false)
    } catch (e) {
      setError(e instanceof Error && e.message ? e.message : 'ما قدرناش نمسح المعايرة')
    }
    setBusy(false)
  }

  async function measure() {
    setBusy(true)
    setError('')
    try {
      // CONTRACT §5.3 (2026-11-30): the plugin resolves { ok: false, error } instead of rejecting
      const r = await eye.calibrate({ knownDistanceCm: cm })
      if (r.ok) {
        calibration.set(true) // §5.1 fallback until the plugin sends distanceCalibrated
        setCleared(false)
        setStep('done')
      } else {
        setError(CALIBRATE_ERROR[r.error] ?? r.error)
        setStep('failed')
      }
    } catch (e) {
      setError(e instanceof Error && e.message ? e.message : 'ما قدرناش نقيس')
      setStep('failed')
    }
    setBusy(false)
  }

  return (
    <ScreenShell nav="none">
      <PageHead title="معايرة المسافة" fallback="/parent" always={fromSetup} />

      {step === 'intro' && cleared && !calibratedNow && (
        <p role="status" style={{ fontWeight: 800, color: 'var(--teal-text)', textAlign: 'center' }}>
          اتمسحت المعايرة. لوكا رجعت للقياس التلقائي.
        </p>
      )}
      {step === 'intro' && error !== '' && (
        <p role="alert" style={{ fontWeight: 800, color: 'var(--red-text)', textAlign: 'center' }}>{error}</p>
      )}

      {step === 'intro' && calibratedNow && !redo && (
        <Card style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <p style={{ fontWeight: 800, lineHeight: 1.7, color: 'var(--teal-text)' }}>لوكا متأكدة: فيه معايرة محفوظة.</p>
          <p className="muted small">
            لو طفل تاني هيستخدم الموبايل، امسح المعايرة وخليه يعاير من الأول.
          </p>
          <Button block variant="outline" onClick={() => void clearSaved()} disabled={busy}>
            امسح المعايرة
          </Button>
          <Button block onClick={() => setRedo(true)} disabled={busy}>
            معايرة من جديد
          </Button>
        </Card>
      )}

      {step === 'intro' && !(calibratedNow && !redo) && (
        <Card style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <p style={{ fontWeight: 700, lineHeight: 1.7 }}>
            عشان لوكا تعرف المسافة بين عين طفلك والشاشة صح، هنقيس حجم {t('عينه هو', 'عينها هي')} مرة واحدة.
          </p>
          <ol style={{ paddingInlineStart: 20, lineHeight: 1.9, fontWeight: 600 }}>
            <li>هات مسطرة أو شريط قياس.</li>
            <li>امسك الموبايل قدام وش الطفل على المسافة اللي هتختارها (من العين للشاشة).</li>
            <li>الطفل يبص على لوكا اللي جوه الدايرة، في نور كويس.</li>
          </ol>
          <label className="field">
            المسافة (سم)
            <div style={{ display: 'flex', gap: 10 }}>
              {DISTANCES.map((d) => (
                <button key={d} type="button" className="choice" aria-pressed={cm === d} onClick={() => setCm(d)} style={{ flex: 1 }}>
                  {d}
                </button>
              ))}
            </div>
          </label>
          <p className="muted small">مش بنحفظ أي صورة.</p>
          <Button block onClick={() => setStep('measure')}>
            جاهزين
          </Button>
        </Card>
      )}

      {step === 'measure' && (
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 14 }}>
          <div
            aria-hidden="true"
            style={{
              width: 230,
              height: 230,
              borderRadius: '50%',
              border: `6px solid ${faceOk ? 'var(--teal)' : '#f0c36b'}`,
              boxShadow: faceOk ? '0 0 0 10px rgba(46, 196, 182, 0.18)' : '0 0 0 10px rgba(255, 201, 60, 0.18)',
              display: 'grid',
              placeItems: 'center',
              background: 'rgba(255,255,255,0.8)',
            }}
          >
            <Mascot pose="front" size={150} alt="" />
          </div>
          <p role="status" style={{ fontWeight: 800, fontSize: 18, color: faceOk ? 'var(--teal-text)' : 'var(--orange-text)', textAlign: 'center' }}>
            {state === null ? 'بنستنى الكاميرا…' : faceOk ? 'شايفين العينين كويس' : (state.reason && REASON_TEXT[state.reason]) || 'مش شايفين العينين كويس'}
          </p>
          <p className="muted" style={{ textAlign: 'center' }}>
            خلّي الموبايل على بُعد <b>{cm} سم</b> وثابت، واطلب من الطفل يبص على لوكا.
          </p>
          <Button block onClick={() => void measure()} disabled={busy || !faceOk}>
            {busy ? 'بنقيس… ثانيتين' : 'قيس دلوقتي'}
          </Button>
          <Button variant="plain" block onClick={() => setStep('intro')} disabled={busy}>
            رجوع
          </Button>
        </div>
      )}

      {step === 'done' && (
        <Card style={{ display: 'flex', flexDirection: 'column', gap: 12, alignItems: 'center', textAlign: 'center' }}>
          <Mascot pose="thumbs" size={130} alt="" />
          <p style={{ fontSize: 20, fontWeight: 800, color: 'var(--teal-text)' }}>تمام! المعايرة خلصت.</p>
          <p className="muted">
            جرّب: قرّب الموبايل وبعّده، والرقم ده لازم يقرب من المسطرة.
          </p>
          <p className="num" style={{ fontSize: 34, fontWeight: 800, color: 'var(--blue-title)' }}>
            {state?.reliable && typeof state.distanceCm === 'number' ? `${Math.round(state.distanceCm)} سم` : '—'}
          </p>
          <Button block onClick={() => navigate('/home', { replace: true })}>
            تمام
          </Button>
          <Button variant="plain" block onClick={() => setStep('intro')}>
            عيد المعايرة
          </Button>
        </Card>
      )}

      {step === 'failed' && (
        <Card style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <p role="alert" style={{ fontWeight: 800, color: 'var(--red-text)' }}>ما قدرناش نقيس المرة دي.</p>
          <p className="muted small">{error}</p>
          <p className="muted">اتأكد إن النور كويس، والوش كله جوه الكاميرا، والموبايل ثابت، وجرّب تاني.</p>
          <Button block onClick={() => setStep('measure')}>
            جرّب تاني
          </Button>
        </Card>
      )}
    </ScreenShell>
  )
}
