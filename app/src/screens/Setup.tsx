// First-run setup, done by the parent on the child's phone (docs/IDEA.md "Parent account":
// first a PIN-protected parent mode on the child's phone, then Firebase linking).
// Steps: name + boy/girl + pet name (2026-11-21) → glasses (decision 2026-11-02) → parent PIN → study / sleep times → permissions.
// Everything is saved on the phone only (lib/profile.ts); the PIN goes to the plugin (`setPin`).
import { useState } from 'react'
import { Navigate, useNavigate } from 'react-router-dom'
import { Icon, type IconName } from '../components/icons.tsx'
import { PinPad } from '../components/PinPad.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Icon3D, Mascot } from '../components/ui.tsx'
import { eye } from '../eye/client.ts'
import { g, profileStore, useProfile, type ChildGender, type Glasses } from '../lib/profile.ts'
import { usePrivacyAccepted } from '../lib/privacy.ts'
import { transitionStore } from '../lib/transitionStore.ts'
import { isWeakPin } from '../lib/pinRules.ts'
import { transitionPhase } from '../lib/transition.ts'

const STEPS = 5

export default function Setup() {
  const navigate = useNavigate()
  const privacyOk = usePrivacyAccepted()
  const profile = useProfile()
  const [step, setStep] = useState(0)
  const [name, setName] = useState(profile.childName)
  const [nick, setNick] = useState(profile.nickname)
  const [gender, setGender] = useState<ChildGender | ''>(profile.gender)
  const [firstPin, setFirstPin] = useState<string | null>(null)
  const [pinMismatch, setPinMismatch] = useState(false)
  const [studyAt, setStudyAt] = useState(profile.schedule.studyAt)
  const [sleepAt, setSleepAt] = useState(profile.schedule.sleepAt)
  const next = () => setStep((s) => Math.min(STEPS - 1, s + 1))
  const child = name.trim() || g(profile, 'طفلك', 'بنتك')
  const t = (boy: string, girl: string) => g({ gender }, boy, girl)

  async function savePin(pin: string) {
    if (firstPin === null && isWeakPin(pin)) return 'الرقم ده سهل أوي (زي 123456 أو 000000)، اختار رقم تاني'
    if (firstPin === null) {
      setFirstPin(pin)
      setPinMismatch(false)
      return true
    }
    if (pin !== firstPin) {
      setFirstPin(null) // start again
      setPinMismatch(true)
      return true
    }
    if (eye.setPin) await eye.setPin({ pin })
    setFirstPin(null)
    next()
    return true
  }

  async function finish() {
    // Menna 2026-11-28: finishing the setup inside a study / sleep transition (e.g. at 19:26 with study at
    // 19:30) locked the phone at once. That one transition is skipped; the next one works as usual.
    const running = transitionPhase(Date.now(), { studyAt, sleepAt })
    if (running.phase !== 'idle') {
      transitionStore.markHandled(running.at)
      try {
        await eye.skipTransition?.({ at: running.at })
      } catch {
        // older plugin: the web side still skips it
      }
    }
    transitionStore.setSchedule({ studyAt, sleepAt })
    profileStore.update({ setupDone: true })
    try {
      await eye.start() // on Android this asks for the camera permission
    } catch {
      // the child can still use the app; monitoring starts when the permission is given
    }
    navigate('/calibrate?from=setup', { replace: true })
  }

  // the parent agrees to the privacy points first (lib/privacy.ts)
  if (!privacyOk) return <Navigate to="/privacy?next=/setup" replace />
  return (
    <ScreenShell nav="none">
      <div className="steps" aria-label={`الخطوة ${step + 1} من ${STEPS}`}>
        {Array.from({ length: STEPS }, (_, i) => (
          <span key={i} aria-current={i === step ? 'step' : undefined} />
        ))}
      </div>

      {step === 0 && (
        <div className="panel setup-card">
          <Mascot pose="sign" size={150} alt="لوكا ماسكة لافتة" />
          <h1>أهلاً بيك! الخطوة دي للأهل</h1>
          <p className="muted">هنظبط لوكا لطفلك في دقيقتين. كل حاجة بتتحفظ على الموبايل ده بس.</p>
          <label className="field" style={{ width: '100%', textAlign: 'start' }}>
            اسم الطفل
            <input value={name} onChange={(e) => setName(e.target.value)} maxLength={30} autoComplete="off" />
          </label>
          <div role="group" aria-label="ولد ولا بنت؟" style={{ width: '100%', display: 'flex', flexDirection: 'column', gap: 6, textAlign: 'start' }}>
            <p style={{ fontWeight: 700 }}>ولد ولا بنت؟</p>
            <div style={{ display: 'flex', gap: 10 }}>
              <button type="button" className="choice" aria-pressed={gender === 'boy'} onClick={() => setGender('boy')}>
                ولد
              </button>
              <button type="button" className="choice" aria-pressed={gender === 'girl'} onClick={() => setGender('girl')}>
                بنت
              </button>
            </div>
          </div>
          <label className="field" style={{ width: '100%', textAlign: 'start' }}>
            {t('بيحب لوكا تناديه بإيه؟', 'بتحب لوكا تناديها بإيه؟')} (اختياري)
            <input value={nick} onChange={(e) => setNick(e.target.value)} maxLength={20} autoComplete="off" />
          </label>
          <Button
            block
            disabled={gender === ''}
            onClick={() => {
              profileStore.update({ childName: name, nickname: nick, gender })
              if (gender && eye.setChildProfile) void eye.setChildProfile({ gender }).catch(() => {})
              next()
            }}
          >
            التالي
          </Button>
        </div>
      )}

      {step === 1 && (
        <div className="panel setup-card">
          <Icon3D name="shield" size={80} />
          <h1>{child} {t('بيلبس نضارة وهو قدام الشاشة؟', 'بتلبس نضارة وهي قدام الشاشة؟')}</h1>
          <p className="muted">لو أيوه، لوكا هتفكّر{t('ه', 'ها')} {t('يلبسها', 'تلبسها')} في أول كل مرة. عمرها ما هتقفل الموبايل بسبب النضارة.</p>
          {(
            [
              ['always', 'أيوه، دايماً'],
              ['no', 'لأ'],
            ] as [Glasses, string][]
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              className="choice"
              aria-pressed={profile.glasses === value}
              onClick={() => {
                profileStore.update({ glasses: value })
                next()
              }}
            >
              {label}
            </button>
          ))}
        </div>
      )}

      {step === 2 && (
        <div className="panel setup-card">
          <Icon3D name="lock" size={72} />
          <h1>{firstPin === null ? 'اختار رقم سري للأهل' : 'اكتب الرقم السري تاني'}</h1>
          <p className="muted">6 أرقام. ما تقولوش للطفل.</p>
          {pinMismatch && (
            <p role="alert" style={{ fontWeight: 700, color: 'var(--red-text)' }}>
              الرقمين مش زي بعض، ابدأ تاني
            </p>
          )}
          <PinPad key={firstPin === null ? 'first' : 'again'} tone="light" onComplete={savePin} />
        </div>
      )}

      {step === 3 && (
        <div className="panel setup-card">
          <Icon3D name="books" size={72} />
          <h1>مواعيد المذاكرة والنوم</h1>
          <p className="muted">لوكا هتفكّر {child} قبلها، وفي الميعاد الموبايل يتقفل.</p>
          <label className="field" style={{ width: '100%', textAlign: 'start' }}>
            المذاكرة
            <input type="time" value={studyAt} onChange={(e) => setStudyAt(e.target.value)} />
          </label>
          <label className="field" style={{ width: '100%', textAlign: 'start' }}>
            النوم
            <input type="time" value={sleepAt} onChange={(e) => setSleepAt(e.target.value)} />
          </label>
          <Button block onClick={next} disabled={!studyAt || !sleepAt}>
            التالي
          </Button>
        </div>
      )}

      {step === 4 && (
        <div className="panel setup-card" style={{ textAlign: 'start', alignItems: 'stretch' }}>
          <h1 style={{ textAlign: 'center' }}>لوكا محتاجة إذن بـ 3 حاجات</h1>
          {(
            [
            ['eye', 'الكاميرا الأمامية', 'عشان تشوف المسافة والرمش. الصورة بتتعالج على الموبايل وبتتمسح على طول: مفيش صور بتتحفظ ولا بتترفع.'],
            ['grid', 'الظهور فوق التطبيقات', 'عشان التنبيه يطلع فوق الألعاب والفيديوهات.'],
            ['bell', 'الإشعارات', 'عشان لوكا تفضل شغالة وتفكّر قبل المذاكرة والنوم.'],
            ] as [IconName, string, string][]
          ).map(([icon, title, text]) => (
            <div key={title} style={{ display: 'flex', gap: 12, alignItems: 'flex-start' }}>
              <span style={{ flex: 'none', width: 42, height: 42, borderRadius: '50%', background: 'var(--teal-soft)', color: 'var(--teal-dark)', display: 'grid', placeItems: 'center' }}>
                <Icon name={icon} size={22} strokeWidth={2.4} />
              </span>
              <div>
                <p style={{ fontWeight: 800, color: 'var(--blue-title)' }}>{title}</p>
                <p className="muted small" style={{ lineHeight: 1.5 }}>
                  {text}
                </p>
              </div>
            </div>
          ))}
          <Button block onClick={() => void finish()}>
            يلا نشغّل لوكا
          </Button>
        </div>
      )}

      {step > 0 && step < STEPS - 1 && step !== 2 && (
        <button type="button" className="imgbtn" style={{ alignSelf: 'center', color: 'var(--blue-title)', fontWeight: 700 }} onClick={() => setStep((s) => s - 1)}>
          رجوع
        </button>
      )}
    </ScreenShell>
  )
}
