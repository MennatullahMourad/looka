// CHILD's phone, parent settings: «موبايل الأهل». Makes a 6-digit code (valid 10 minutes) for the
// parent's phone, shows how many parent phones are linked, and can remove them all.
import { useEffect, useState } from 'react'
import { formatClock } from '../lib/countdown.ts'
import { link, useLinkRole } from '../services/link.ts'
import { Button, Card } from './ui.tsx'

export function ChildLinkCard() {
  const role = useLinkRole()
  const [code, setCode] = useState<{ code: string; expiresAt: number } | null>(null)
  const [now, setNow] = useState(() => Date.now())
  const [parents, setParents] = useState<number | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  const isChild = role?.role === 'child'
  useEffect(() => {
    if (!isChild) return
    link.countParents().then(setParents, () => setParents(null))
  }, [isChild, code])
  useEffect(() => {
    if (!code) return
    const id = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(id)
  }, [code])

  if (!link.available()) {
    return (
      <Card>
        <h2 style={{ fontSize: 18, color: 'var(--text)' }}>موبايل الأهل</h2>
        <p className="muted small">الربط مش متاح في النسخة دي من التطبيق.</p>
      </Card>
    )
  }
  if (role?.role === 'parent') return null

  const left = code ? Math.max(0, Math.round((code.expiresAt - now) / 1000)) : 0

  async function make() {
    setBusy(true)
    setError('')
    try {
      setCode(await link.createCode())
      setNow(Date.now())
    } catch {
      setError('مش قادرين نعمل كود دلوقتي. اتأكد من النت.')
    }
    setBusy(false)
  }

  async function unlink() {
    setBusy(true)
    try {
      await link.unlinkAll()
      setParents(0)
      setCode(null)
    } catch {
      setError('ما اتلغاش. اتأكد من النت.')
    }
    setBusy(false)
  }

  return (
    <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <h2 style={{ fontSize: 18, color: 'var(--text)' }}>موبايل الأهل</h2>
      <p className="muted small">تابع اليوم وغيّر المواعيد من موبايلك.</p>
      {isChild && parents !== null && (
        <p style={{ fontWeight: 700 }}>{parents > 0 ? `مربوط بـ ${parents} موبايل` : 'مش مربوط بأي موبايل لسه'}</p>
      )}
      {code && left > 0 ? (
        <div style={{ textAlign: 'center', display: 'flex', flexDirection: 'column', gap: 4 }}>
          <p className="muted small">اكتب الكود ده على موبايلك</p>
          <p className="num" dir="ltr" style={{ fontSize: 38, fontWeight: 800, letterSpacing: 8, color: 'var(--blue-title)' }}>
            {code.code}
          </p>
          <p className="muted small">صالح لمدة {formatClock(left)}</p>
          <div style={{ display: 'flex', gap: 10 }}>
            <Button
              style={{ flex: 1 }}
              disabled={busy}
              onClick={() =>
                void link.countParents().then((n) => {
                  setParents(n)
                  if (n > 0) setCode(null)
                  else setError('لسه ما اترابطش. اكتب الكود على موبايلك الأول.')
                })
              }
            >
              تمام
            </Button>
            <Button variant="outline" style={{ flex: 1 }} onClick={() => void make()} disabled={busy}>
              كود تاني
            </Button>
          </div>
        </div>
      ) : (
        <Button onClick={() => void make()} disabled={busy}>
          {busy ? 'لحظة…' : 'اعمل كود ربط'}
        </Button>
      )}
      {isChild && (parents ?? 0) > 0 && (
        <Button variant="plain" onClick={() => void unlink()} disabled={busy}>
          إلغاء ربط كل موبايلات الأهل
        </Button>
      )}
      <p role="alert" style={{ minHeight: 18, fontWeight: 700, color: 'var(--red-text)' }}>
        {error}
      </p>
    </Card>
  )
}
