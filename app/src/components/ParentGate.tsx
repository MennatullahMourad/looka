// Parent mode on the child's phone is behind the parent PIN (docs/IDEA.md: "first a
// PIN-protected parent mode on the child's phone"). Once opened it stays open for a few minutes
// or until the parent taps "قفل وضع الأهل". The PIN is checked by the plugin (`unlock`).
// Not in CONTRACT v0.1: using `unlock` to check the PIN when the phone is not locked.
import { useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { eye } from '../eye/client.ts'
import { parentMode } from '../lib/parentMode.ts'
import { PinPad } from './PinPad.tsx'
import { ScreenShell } from './ScreenShell.tsx'
import { Icon3D } from './ui.tsx'
import { lockoutText } from '../lib/pinRules.ts'

export function ParentGate({ children }: { children: ReactNode }) {
  const [, setTick] = useState(0)
  if (parentMode.isOpen()) return <>{children}</>

  async function tryPin(pin: string) {
    const { unlocked, lockedForMs } = await eye.unlock({ pin })
    if (lockedForMs) return lockoutText(lockedForMs)
    if (!unlocked) return false
    parentMode.open()
    setTick((t) => t + 1)
    return true
  }

  return (
    <ScreenShell nav="none" background="parent">
      <div className="panel" style={{ marginTop: 20 }}>
        <Icon3D name="shield" size={76} />
        <h1>وضع الأهل</h1>
        <p className="muted">اكتب الرقم السري عشان تفتح.</p>
        <PinPad tone="light" onComplete={tryPin} />
        <Link to="/home" style={{ fontWeight: 700 }}>
          رجوع لصفحة الطفل
        </Link>
      </div>
    </ScreenShell>
  )
}
