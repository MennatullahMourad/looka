// Decision 2026-11-02, stage 2: if the parent said the child wears glasses, Looka asks once per
// session "did you put on your glasses?" and the child taps to confirm. No model, never a lock.
import { useState } from 'react'
import { useProfile } from '../lib/profile.ts'
import { Button, Mascot } from './ui.tsx'
import { useG } from '../lib/profile.ts'

let askedThisSession = false

export function GlassesCheck() {
  const t = useG()
  const profile = useProfile()
  const [open, setOpen] = useState(() => profile.glasses === 'always' && !askedThisSession)
  if (!open) return null

  function done() {
    askedThisSession = true
    setOpen(false)
  }

  return (
    <div className="modal" role="dialog" aria-modal="true" aria-labelledby="glasses-title">
      <div className="panel">
        <Mascot pose="question" size={130} alt="لوكا بتسأل" />
        <h1 id="glasses-title">{t('لبست نضارتك؟', 'لبستي نضارتك؟')}</h1>
        <p className="muted">عينك بتشوف أحسن وبتتعب أقل لما تلبسها.</p>
        <Button block onClick={done}>
          {t('أيوه، لبستها', 'أيوه، لبستها')}
        </Button>
        <Button variant="plain" block onClick={done}>
          {t('هلبسها دلوقتي', 'هلبسها دلوقتي')}
        </Button>
      </div>
    </div>
  )
}
