// Parent settings (design board: Parent Dashboard → Settings): child's name, glasses, study and
// sleep times, change the PIN. Saved on the child's phone (lib/profile.ts); the times also go to
// the plugin through the transition store. «موبايل الأهل» links a parent phone (Firebase).
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { ChildLinkCard } from '../components/ChildLinkCard.tsx'
import { KingdomSettingsCard } from '../components/KingdomSettingsCard.tsx'
import { PinPad } from '../components/PinPad.tsx'
import { ExceptionsCard } from '../components/ExceptionsCard.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { PageHead } from '../components/PageHead.tsx'
import { Button, Card } from '../components/ui.tsx'
import { eye } from '../eye/client.ts'
import { parentMode } from '../lib/parentMode.ts'
import { profileStore, useProfile } from '../lib/profile.ts'
import { transitionStore, useTransitionStore } from '../lib/transitionStore.ts'
import { useVoiceSetting, voiceSetting } from '../lib/voice.ts'
import { isWeakPin, lockoutText } from '../lib/pinRules.ts'

export default function ParentSettings() {
  const voiceOn = useVoiceSetting()
  const navigate = useNavigate()
  const profile = useProfile()
  const { schedule, demo } = useTransitionStore()
  const real = demo ? demo.savedSchedule : schedule
  const [studyAt, setStudyAt] = useState(real.studyAt)
  const [sleepAt, setSleepAt] = useState(real.sleepAt)
  const [saved, setSaved] = useState(false)
  const [pinStep, setPinStep] = useState<'idle' | 'current' | 'first' | 'again' | 'done' | 'mismatch'>('idle')
  const [firstPin, setFirstPin] = useState('')

  function save() {
    transitionStore.setSchedule({ studyAt, sleepAt })
    setSaved(true)
  }

  async function onPin(pin: string) {
    // Menna 2026-11-28: the current PIN first, like any app (also counts wrong tries / the 1-minute wait)
    if (pinStep === 'current') {
      const { unlocked, lockedForMs } = await eye.unlock({ pin })
      if (lockedForMs) return lockoutText(lockedForMs)
      if (!unlocked) return false
      setPinStep('first')
      return true
    }
    if ((pinStep === 'first' || pinStep === 'mismatch') && isWeakPin(pin)) return 'الرقم ده سهل أوي (زي 123456 أو 000000)، اختار رقم تاني'
    if (pinStep === 'first' || pinStep === 'mismatch') {
      setFirstPin(pin)
      setPinStep('again')
      return true
    }
    if (pin !== firstPin) {
      setPinStep('mismatch')
      return true
    }
    if (!eye.setPin) return false
    await eye.setPin({ pin })
    setFirstPin('')
    setPinStep('done')
    return true
  }

  return (
    <ScreenShell nav="parent">
      <PageHead title="الإعدادات" fallback="/parent" />

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)' }}>المواعيد</h2>
        <label className="field">
          ميعاد المذاكرة
          <input type="time" value={studyAt} onChange={(e) => { setStudyAt(e.target.value); setSaved(false) }} />
        </label>
        <label className="field">
          ميعاد النوم
          <input type="time" value={sleepAt} onChange={(e) => { setSleepAt(e.target.value); setSaved(false) }} />
        </label>
        <Button block onClick={save} disabled={!studyAt || !sleepAt}>
          حفظ
        </Button>
        <p role="status" className="small" style={{ minHeight: 20, color: 'var(--teal-text)', fontWeight: 700 }}>
          {saved ? 'اتحفظ على الموبايل ده.' : ''}
        </p>
      </Card>

      <ExceptionsCard />

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)' }}>حقوق الحكايات</h2>
        <Button variant="outline" onClick={() => navigate('/credits')}>
          اعرض الحقوق
        </Button>
      </Card>


      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)' }}>الطفل</h2>
        <label className="field">
          الاسم
          <input value={profile.childName} maxLength={30} onChange={(e) => profileStore.update({ childName: e.target.value })} autoComplete="off" />
        </label>
        <label className="field">
          اسم الدلع (لوكا بتناديه بيه، اختياري)
          <input value={profile.nickname} maxLength={20} onChange={(e) => profileStore.update({ nickname: e.target.value })} autoComplete="off" />
        </label>
        <div style={{ display: 'flex', gap: 10 }}>
          {(
            [
              ['boy', 'ولد'],
              ['girl', 'بنت'],
            ] as const
          ).map(([value, label]) => (
            <button
              key={value}
              type="button"
              className="choice"
              aria-pressed={profile.gender === value}
              onClick={() => {
                profileStore.update({ gender: value })
                if (eye.setChildProfile) void eye.setChildProfile({ gender: value }).catch(() => {})
              }}
            >
              {label}
            </button>
          ))}
        </div>
      </Card>

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)' }}>النضارة</h2>
        <div style={{ display: 'flex', gap: 10 }}>
          <button type="button" className="choice" aria-pressed={profile.glasses === 'always'} onClick={() => profileStore.update({ glasses: 'always' })}>
            بيلبس دايماً
          </button>
          <button type="button" className="choice" aria-pressed={profile.glasses === 'no'} onClick={() => profileStore.update({ glasses: 'no' })}>
            مش بيلبس
          </button>
        </div>
      </Card>

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <div className="row">
          <h2 style={{ fontSize: 18, color: 'var(--text)' }}>لوكا بتتكلم</h2>
          <button type="button" className="switch" role="switch" aria-checked={voiceOn} aria-label="التنبيهات بالصوت" onClick={() => voiceSetting.set(!voiceOn, eye)} />
        </div>
        <p className="muted small">لوكا بتقول التنبيه بصوتها.</p>
      </Card>

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10, alignItems: 'center' }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)', alignSelf: 'flex-start' }}>الرقم السري</h2>
        {pinStep === 'idle' || pinStep === 'done' ? (
          <>
            {pinStep === 'done' && <p style={{ fontWeight: 700, color: 'var(--teal-text)' }}>اتغيّر الرقم السري.</p>}
            <Button variant="outline" onClick={() => setPinStep('current')} disabled={!eye.setPin}>
              تغيير الرقم السري
            </Button>
          </>
        ) : (
          <>
            <p style={{ fontWeight: 700 }}>
              {pinStep === 'current' ? 'اكتب الرقم الحالي' : pinStep === 'again' ? 'اكتب الرقم الجديد تاني' : 'اكتب الرقم الجديد'}
            </p>
            {pinStep === 'mismatch' && (
              <p role="alert" style={{ fontWeight: 700, color: 'var(--red-text)' }}>
                الرقمين مش زي بعض، ابدأ تاني
              </p>
            )}
            <PinPad key={pinStep === 'current' ? 'current' : pinStep === 'again' ? 'again' : 'first'} tone="light" onComplete={onPin} />
          </>
        )}
      </Card>

      <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)' }}>معايرة المسافة</h2>
        <p className="muted small">مرة واحدة بمسطرة، عشان المسافة تبقى أدق.</p>
        <Button variant="outline" onClick={() => navigate('/calibrate')}>
          ابدأ المعايرة
        </Button>
      </Card>

      <ChildLinkCard />

      <KingdomSettingsCard />

      <Button variant="outline" onClick={() => navigate('/lab')}>
        التجارب والعرض
      </Button>

      <Button
        variant="plain"
        block
        onClick={() => {
          parentMode.close()
          navigate('/home')
        }}
      >
        قفل وضع الأهل
      </Button>
    </ScreenShell>
  )
}
