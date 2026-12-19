// T0 (PROJECT.md AI plan): the numeric signal log on the child's phone — numbers only, never pictures.
// For the team's tests (reading recordings, tuning); off by default. Android only.
import { useEffect, useState } from 'react'
import { eye } from '../eye/client.ts'
import { Card } from './ui.tsx'

type Info = Awaited<ReturnType<NonNullable<typeof eye.getSignalLogInfo>>>

export function SignalLogCard() {
  const [info, setInfo] = useState<Info | null>(null)
  useEffect(() => {
    if (!eye.getSignalLogInfo) return
    let alive = true
    eye.getSignalLogInfo().then((i) => alive && setInfo(i)).catch(() => {})
    return () => {
      alive = false
    }
  }, [])
  if (!eye.setSignalLog || !info) return null

  async function toggle() {
    if (!info) return
    await eye.setSignalLog!({ on: !info.on })
    setInfo(await eye.getSignalLogInfo!())
  }

  return (
    <Card style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <h2 style={{ fontSize: 18, color: 'var(--text)', flex: 1 }}>تحسين دقة لوكا</h2>
        <button type="button" role="switch" aria-checked={info.on} aria-label="تحسين دقة لوكا" className="switch" onClick={() => void toggle()} />
      </div>
      <p className="muted small">
        لوكا بتحفظ أرقام القياس عشان تفهم طفلك أكتر. مفيش صور، والأرقام مش بتخرج من الموبايل.
      </p>
      {info.files > 0 && <p className="small muted">{(info.bytes / 1_048_576).toFixed(1)} MB</p>}
      {info.detector && (
        <p className="small muted" dir="ltr">
          blink detector: {info.detector.main} / shadow {info.detector.shadow ?? '-'}
          {info.detector.fallback ? ` / FALLBACK: ${info.detector.fallback}` : ''}
        </p>
      )}
    </Card>
  )
}
