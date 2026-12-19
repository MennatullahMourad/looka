// Parent settings on the child's phone: the end of the school term (when the next kingdom may open)
// and, clearly labelled, two DEMO buttons to show the kingdom opening without waiting a term.
import { KINGDOMS, starsIn, starsStore, useStars } from '../lib/kingdoms.ts'
import { localDate } from '../lib/todayStats.ts'
import { Button, Card, Chip } from './ui.tsx'
import { useDemoMode } from '../lib/demoMode.ts'

export function KingdomSettingsCard() {
  const demoOn = useDemoMode()
  const s = useStars()
  const kingdom = KINGDOMS[s.kingdom]!
  return (
    <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <h2 style={{ fontSize: 18, color: 'var(--text)' }}>الممالك والنجوم</h2>
      <p className="muted small">
        {kingdom.name}: {starsIn(s)} من {kingdom.target} نجمة. المملكة الجاية بتتفتح آخر الترم.
      </p>
      <label className="field">
        آخر يوم في الترم
        <input
          type="date"
          value={localDate(s.termEndsAt - 1)}
          onChange={(e) => {
            const [y, m, d] = e.target.value.split('-').map(Number)
            if (y && m && d) starsStore.setTermEnd(new Date(y, m - 1, d + 1).getTime())
          }}
        />
      </label>
      {/* demo buttons only in «وضع العرض» (Menna 2026-11-28) */}
      {demoOn && (
      <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
        <Chip tone="purple">وضع العرض</Chip>
        {s.demo && <span className="muted small">الأرقام دي فيها تجربة</span>}
      </div>
      )}
      {demoOn && (
      <div style={{ display: 'flex', gap: 10 }}>
        <Button variant="outline" style={{ flex: 1 }} onClick={() => starsStore.demoAddStars(10)}>
          +10 نجوم
        </Button>
        <Button variant="outline" style={{ flex: 1 }} onClick={() => starsStore.demoEndTerm()}>
          الترم خلص دلوقتي
        </Button>
      </div>
      )}
    </Card>
  )
}
