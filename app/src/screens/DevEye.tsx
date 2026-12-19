// DEV only (route is registered only in dev builds): drive the mock LookaEye plugin.
import { useState } from 'react'
import { Button, Card } from '../components/ui.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { PageHead } from '../components/PageHead.tsx'
import type { Scenario } from '../eye/engine.ts'
import { mockEye } from '../eye/client.ts'
import type { EyeEvent } from '../eye/types.ts'
import { useEyeEvents, useEyeState } from '../eye/useEye.ts'

const SCENARIOS: { id: Scenario; label: string }[] = [
  { id: 'relaxed', label: 'مرتاح' },
  { id: 'too_close', label: 'قريب' },
  { id: 'low_blink', label: 'رمش قليل' },
  { id: 'long_stare', label: 'تحديق' },
  { id: 'tired', label: 'تعبان' },
  { id: 'unreliable', label: 'مش موثوق' },
]

export default function DevEye() {
  const mock = mockEye // a const stays narrowed inside the callbacks below
  const state = useEyeState()
  const [events, setEvents] = useState<EyeEvent[]>([])
  const [scenario, setScenario] = useState<Scenario>(mock?.getScenario() ?? 'relaxed')
  useEyeEvents((e) => setEvents((prev) => [e, ...prev].slice(0, 10)))

  if (mock === null) {
    return (
      <ScreenShell>
        <Card>الإضافة الحقيقية شغّالة، مفيش محاكي.</Card>
      </ScreenShell>
    )
  }

  return (
    <ScreenShell>
      <PageHead title="لوحة محاكي العين" fallback="/lab" />
      <Card className="dev">
        <h2>السيناريو</h2>
        <div className="dev__scenarios">
          {SCENARIOS.map((s) => (
            <Button
              key={s.id}
              variant={s.id === scenario ? 'primary' : 'purple'}
              onClick={() => {
                mock.setScenario(s.id)
                setScenario(s.id)
              }}
            >
              {s.label}
            </Button>
          ))}
          <Button variant="yellow" onClick={() => mock.triggerEyesClosed()}>
            عيني مقفولة
          </Button>
        </div>
      </Card>
      <Card className="dev">
        <h2>eyeState</h2>
        <pre>{JSON.stringify(state, null, 2)}</pre>
      </Card>
      <Card className="dev">
        <h2>eyeEvent (آخر 10)</h2>
        <pre>{JSON.stringify(events, null, 2)}</pre>
      </Card>
    </ScreenShell>
  )
}
