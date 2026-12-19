// Looka's eye battery (Menna 2026-11-28): a small battery on Home and the map (never over games or
// other apps). When it runs low, Looka gets tired and then falls asleep and asks for a rest.
// The level comes from the eye service (EyeState.eyeBattery; rules in eye/eyeBattery.ts).
import { BATTERY_LINES } from '../lib/alertContent.ts'
import { batteryMood, type BatteryMood } from '../eye/eyeBattery.ts'
import { Mascot } from './ui.tsx'

const COLOR: Record<BatteryMood, string> = {
  good: '#3cc46b',
  ok: '#f5b82e',
  tired: '#f08a3c',
  empty: '#e5534b',
}

/** The battery drawing; fills from the start side (the right in Arabic). */
export function BatteryIcon({ level, width = 34 }: { level: number; width?: number }) {
  const h = Math.round(width * 0.5)
  const color = COLOR[batteryMood(level)]
  return (
    <span aria-hidden style={{ display: 'inline-flex', alignItems: 'center' }}>
      <span
        style={{
          width, height: h, borderRadius: 5, border: '2px solid var(--text)', padding: 2, boxSizing: 'border-box',
          display: 'flex', justifyContent: 'flex-start', opacity: 0.9,
        }}
      >
        <span style={{ width: `${Math.max(6, level)}%`, height: '100%', borderRadius: 2, background: color, transition: 'width 0.6s, background 0.6s' }} />
      </span>
      <span style={{ width: 3, height: h * 0.45, borderStartEndRadius: 2, borderEndEndRadius: 2, background: 'var(--text)', opacity: 0.55 }} />
    </span>
  )
}

/** Small pill: battery + «بطارية عينينا». */
export function EyeBatteryChip({ level }: { level: number }) {
  return (
    <span className="pill" aria-label={`بطارية عينينا ${level}%`} style={{ fontSize: 13, padding: '3px 10px', gap: 6, background: 'var(--card)', color: 'var(--text)', fontWeight: 700 }}>
      <BatteryIcon level={level} width={28} />
      بطارية عينينا
    </span>
  )
}

/** Looka tired / asleep when the battery is low, or sleepy in the last 10 minutes before bedtime
 *  (the dimming phase; the level itself does not change). Nothing to tap: the rest itself charges it. */
export function EyeBatteryCard({ level, sleepSoon = false }: { level: number; sleepSoon?: boolean }) {
  const mood = batteryMood(level)
  const line = sleepSoon ? BATTERY_LINES.sleepSoon : mood === 'tired' || mood === 'empty' ? BATTERY_LINES[mood] : null
  if (line === null) return null
  const edge = sleepSoon ? '#7a6be0' : COLOR[mood]
  return (
    <div className="card" role="status" style={{ display: 'flex', alignItems: 'center', gap: 12, borderInlineStart: `5px solid ${edge}` }}>
      <Mascot pose={sleepSoon || mood === 'empty' ? 'sleep' : 'think'} size={64} alt="" />
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 6 }}>
        <p style={{ fontWeight: 800, fontSize: 17, color: 'var(--blue-title)' }}>{line}{sleepSoon ? ' 🌙' : ''}</p>
        <BatteryIcon level={level} width={44} />
      </div>
    </div>
  )
}
