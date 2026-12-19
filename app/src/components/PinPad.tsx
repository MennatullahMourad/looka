// 6-digit PIN pad used by the lock screen, the parent gate and the setup.
// The digits are kept only in this component's state and cleared after each try;
// they are never logged or stored here (the plugin verifies / stores the PIN natively).
import { useState } from 'react'
import { Icon } from './icons.tsx'

import { PIN_LENGTH } from '../lib/pinRules.ts'
export { PIN_LENGTH }
const KEYS = ['1', '2', '3', '4', '5', '6', '7', '8', '9', '', '0', 'clear'] as const

export function PinPad({
  onComplete,
  errorText = 'الرقم غلط، جرّب تاني',
  tone = 'night',
}: {
  /** Called with the 6 digits; return false to show `errorText`, a string to show that text, anything else = accepted. */
  onComplete: (pin: string) => Promise<boolean | string | void> | boolean | string | void
  errorText?: string
  tone?: 'night' | 'light'
}) {
  const [pin, setPin] = useState('')
  const [error, setError] = useState<string | false>(false)
  const [busy, setBusy] = useState(false)

  async function press(key: string) {
    if (busy) return
    setError(false)
    if (key === 'clear') {
      setPin((p) => p.slice(0, -1))
      return
    }
    const next = (pin + key).slice(0, PIN_LENGTH)
    setPin(next)
    if (next.length < PIN_LENGTH) return
    setBusy(true)
    try {
      const ok = await onComplete(next)
      if (ok === false) setError(errorText)
      else if (typeof ok === 'string') setError(ok)
    } catch {
      setError(errorText) // e.g. the plugin is missing: never treat an error as success
    } finally {
      setPin('')
      setBusy(false)
    }
  }

  return (
    <div className={`pin pin--${tone}`} style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10 }}>
      <div className="pin__dots" aria-label={`${pin.length} من ${PIN_LENGTH} أرقام`}>
        {Array.from({ length: PIN_LENGTH }, (_, i) => (
          <span key={i} className={`pin__dot${i < pin.length ? ' pin__dot--on' : ''}`} />
        ))}
      </div>
      <p role="alert" style={{ minHeight: 24, fontWeight: 700 }}>
        {error || ''}
      </p>
      <div className="pin__pad">
        {KEYS.map((key, i) =>
          key === '' ? (
            <span key={i} />
          ) : (
            <button
              key={i}
              type="button"
              className={`pin__key${key === 'clear' ? ' pin__key--clear' : ''}`}
              onClick={() => void press(key)}
              aria-label={key === 'clear' ? 'مسح' : key}
            >
              {key === 'clear' ? <Icon name="backspace" /> : key}
            </button>
          ),
        )}
      </div>
    </div>
  )
}
