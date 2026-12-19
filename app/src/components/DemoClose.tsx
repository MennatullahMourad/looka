// ✕ in «وضع العرض» only: closes a rest / break before its timer ends (the timer still shows the real time).
import { useDemoMode } from '../lib/demoMode.ts'
import { Icon } from './icons.tsx'

export function DemoClose({ onClose }: { onClose: () => void }) {
  if (!useDemoMode()) return null
  return (
    <button
      type="button"
      aria-label="اقفل (وضع العرض)"
      onClick={onClose}
      className="roundbtn roundbtn--white roundbtn--small"
      style={{ position: 'absolute', top: 'calc(max(env(safe-area-inset-top), 28px) + 12px)', insetInlineStart: 14, zIndex: 5 }}
    >
      <Icon name="close" size={20} strokeWidth={2.6} />
    </button>
  )
}
