// PARENT phone (e.g. Safari on the parent's iPhone): enter the 6-digit code shown on the child's
// phone (الأهل ← الإعدادات ← موبايل الأهل). Then /parent/remote. No account, no e-mail.
import { useState } from 'react'
import { Navigate, useNavigate, useSearchParams } from 'react-router-dom'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Card, Mascot } from '../components/ui.tsx'
import { link, useLinkRole } from '../services/link.ts'
import type { ClaimResult } from '../services/linkController.ts'

const MESSAGES: Record<Exclude<ClaimResult, 'ok'>, string> = {
  bad_code: 'الكود 6 أرقام.',
  unknown_or_expired: 'الكود ده مش صح أو خلص وقته. اعمل كود جديد من موبايل الطفل.',
  offline: 'مش قادرين نوصل دلوقتي. اتأكد من النت وجرّب تاني.',
}

export default function ParentLink() {
  const navigate = useNavigate()
  const role = useLinkRole()
  const [params] = useSearchParams()
  const adding = params.get('add') === '1' // one more child (Menna 2026-11-28)
  const [code, setCode] = useState('')
  const [name, setName] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  if (role?.role === 'parent' && !adding) return <Navigate to="/parent/remote" replace />

  async function submit() {
    setBusy(true)
    setError('')
    const r = await link.claim(code, name)
    setBusy(false)
    if (r === 'ok') navigate('/parent/remote', { replace: true })
    else setError(MESSAGES[r])
  }

  return (
    <ScreenShell nav="none">
      <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 8, paddingTop: 10 }}>
        <Mascot pose="front" size={150} alt="" />
        <h1>{adding ? 'ضيف موبايل طفل كمان' : 'اربط موبايلك بموبايل طفلك'}</h1>
      </div>
      <Card style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
        {!link.available() ? (
          <p role="alert" style={{ fontWeight: 700 }}>الربط مش متاح في النسخة دي من التطبيق.</p>
        ) : (
          <>
            <ol style={{ paddingInlineStart: 20, lineHeight: 1.8, fontWeight: 600 }}>
              <li>على موبايل الطفل: افتح وضع الأهل ← الإعدادات ← «موبايل الأهل».</li>
              <li>دوس «اعمل كود»، وهيظهر 6 أرقام.</li>
              <li>اكتب الأرقام هنا.</li>
            </ol>
            <label className="field">
              اسم الطفل (بيتحفظ على موبايلك بس)
              <input value={name} maxLength={30} onChange={(e) => setName(e.target.value)} />
            </label>
            <label className="field">
              كود الربط
              <input
                value={code}
                inputMode="numeric"
                autoComplete="one-time-code"
                maxLength={8}
                dir="ltr"
                className="num"
                style={{ fontSize: 26, letterSpacing: 6, textAlign: 'center' }}
                onChange={(e) => {
                  setCode(e.target.value)
                  setError('')
                }}
              />
            </label>
            <Button block onClick={() => void submit()} disabled={busy || code.trim().length < 6}>
              {busy ? 'لحظة…' : 'اربط'}
            </Button>
            <p role="alert" style={{ minHeight: 22, fontWeight: 700, color: 'var(--red-text)' }}>
              {error}
            </p>
          </>
        )}
      </Card>
      <Button variant="plain" block onClick={() => navigate(adding ? '/parent/remote' : '/welcome')}>
        رجوع
      </Button>
    </ScreenShell>
  )
}
