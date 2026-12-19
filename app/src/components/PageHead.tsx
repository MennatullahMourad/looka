// Shared header for inner screens: a back arrow (points right in RTL) + the title.
// Back goes to the previous screen when there is one, else to `fallback`.
// `always` skips the history and goes straight to `fallback` (e.g. after the first-time setup).
// Not used on Home, the alerts, Lock / Transition or any screen the child must stay on.
import { useLocation, useNavigate } from 'react-router-dom'
import { Icon } from './icons.tsx'

export function PageHead({
  title,
  fallback,
  always = false,
  label = 'رجوع',
}: {
  title: string
  fallback: string
  always?: boolean
  label?: string
}) {
  const navigate = useNavigate()
  const { key } = useLocation()
  const hasHistory = key !== 'default'
  return (
    <div className="pagehead">
      <button
        type="button"
        className="imgbtn"
        aria-label={label}
        onClick={() => (hasHistory && !always ? navigate(-1) : navigate(fallback, { replace: true }))}
        style={{ color: 'var(--blue-title)' }}
      >
        <Icon name="back" size={26} strokeWidth={2.6} />
      </button>
      <h1>{title}</h1>
      <span aria-hidden="true" />
    </div>
  )
}
