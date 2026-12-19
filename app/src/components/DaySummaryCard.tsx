// "ملخص النهارده" card: the CONTRACT §4 DailySummary as tiles. Used on the child's phone (parent
// mode) and on a linked parent phone.
import type { ReactNode } from 'react'
import type { DailySummary } from '../eye/types.ts'
import { VISUAL_LOAD_TEXT } from '../lib/eyeText.ts'
import { Icon, type IconName } from './icons.tsx'
import { Card } from './ui.tsx'
import { count, W } from '../lib/arabicCount.ts'

function hoursMinutes(min: number): string {
  const h = Math.floor(min / 60)
  const m = min % 60
  return h > 0 ? `${h}س ${m}د` : `${m}د`
}

function SummaryTile({ icon, color, bg, label, value }: { icon: IconName; color: string; bg: string; label: string; value: string }) {
  return (
    <div style={{ padding: '10px 12px', borderRadius: 18, background: bg, display: 'flex', flexDirection: 'column', gap: 4 }}>
      <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 13, fontWeight: 700, color: 'var(--muted)' }}>
        <span style={{ color }}>
          <Icon name={icon} size={18} strokeWidth={2.4} />
        </span>
        {label}
      </span>
      <span style={{ fontSize: 20, fontWeight: 800, color }}>{value}</span>
    </div>
  )
}

export function DaySummaryCard({ summary, badge, footer }: { summary: DailySummary | null; badge?: ReactNode; footer?: ReactNode }) {
  const s = summary
  return (
    <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div className="row">
        <h2 style={{ fontSize: 19 }}>ملخص النهارده</h2>
        {badge}
      </div>
      {s ? (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 10 }}>
          <SummaryTile icon="clock" color="var(--teal-text)" bg="var(--tile-mint)" label="وقت الشاشة" value={hoursMinutes(s.screenMin)} />
          <SummaryTile icon="eye" color="var(--orange-text)" bg="var(--tile-peach)" label="الحمل البصري" value={VISUAL_LOAD_TEXT[s.visualLoad]} />
          <SummaryTile icon="check" color="var(--blue)" bg="var(--tile-sky)" label="الاستراحات" value={`${s.eyeBreaks.done}/${s.eyeBreaks.planned}`} />
          <SummaryTile icon="book" color="var(--purple-text)" bg="var(--tile-lilac)" label="حكايات اتقرت" value={String(s.storiesFinished)} />
          <SummaryTile icon="eye" color="var(--red-text)" bg="var(--tile-peach)" label="قرب من الشاشة" value={count(s.tooCloseAlerts, W.marra)} />
          <SummaryTile icon="chart" color="var(--blue-title)" bg="var(--tile-sky)" label="أطول قعدة" value={hoursMinutes(s.longestSessionMin)} />
        </div>
      ) : (
        <p className="muted">لسه مفيش بيانات النهارده.</p>
      )}
      {footer}
    </Card>
  )
}
