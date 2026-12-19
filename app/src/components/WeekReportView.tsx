// The weekly report body (praise, daily bars, tiles, tips), shared by the report page on the child's phone
// (ParentReports) and the parent's own phone (ParentRemote, from the synced `week`).
import { Card, Icon3D } from './ui.tsx'
import type { WeekDay, WeekTotals } from '../lib/weekReport.ts'

export function WeekReportView({ days, t, praise, tips, name, praiseTitle, showStudies = true }: {
  days: WeekDay[]
  t: WeekTotals
  praise: string[]
  tips: string[]
  name: string
  praiseTitle: string
  /** study claims live on the child's phone only: hide the tile elsewhere */
  showStudies?: boolean
}) {
  const max = Math.max(30, t.maxDayMin)
  return (
    <>
      {t.daysUsed === 0 && praise.length === 0 ? (
        <Card style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <Icon3D name="cloud" size={56} />
          <p style={{ fontWeight: 700 }}>لسه مفيش أيام كفاية. التقرير بيتملي لوحده مع استخدام {name} للموبايل.</p>
        </Card>
      ) : (
        <>
          {praise.length > 0 && (
            <Card style={{ display: 'flex', flexDirection: 'column', gap: 8, borderInlineStart: '5px solid #3cc46b' }}>
              <h2 style={{ fontSize: 18, color: 'var(--text)', display: 'flex', alignItems: 'center', gap: 8 }}>
                <Icon3D name="star" size={30} /> {praiseTitle}
              </h2>
              <ul style={{ margin: 0, paddingInlineStart: 20, display: 'flex', flexDirection: 'column', gap: 4, fontWeight: 700 }}>
                {praise.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </Card>
          )}

          <Card style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            <h2 style={{ fontSize: 18, color: 'var(--text)' }}>وقت الشاشة كل يوم (دقيقة)</h2>
            <div style={{ display: 'flex', alignItems: 'flex-end', gap: 8, height: 150 }} role="img" aria-label="وقت الشاشة لكل يوم">
              {days.map((d) => {
                const v = d.summary?.screenMin ?? 0
                return (
                  <div key={d.date} style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 4, height: '100%', justifyContent: 'flex-end' }}>
                    <span className="num small" style={{ color: 'var(--blue-title)' }}>{d.summary ? v : '–'}</span>
                    <span
                      style={{
                        width: '100%', height: `${Math.max(4, (v / max) * 120)}px`, borderRadius: '10px 10px 4px 4px',
                        background: d.summary ? (d.isToday ? 'linear-gradient(180deg, #9ad0ff, #6fb2f2)' : 'linear-gradient(180deg, #6fb2f2, var(--blue))') : 'var(--border)',
                      }}
                    />
                  </div>
                )
              })}
            </div>
            <div style={{ display: 'flex', gap: 8 }}>
              {days.map((d) => (
                <span key={d.date} className="small muted" style={{ flex: 1, textAlign: 'center', fontSize: 11, fontWeight: d.isToday ? 800 : 400 }}>
                  {d.isToday ? 'النهارده' : d.label}
                </span>
              ))}
            </div>
          </Card>

          <Card style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            <h2 style={{ fontSize: 18, color: 'var(--text)' }}>الأسبوع ده</h2>
            <div className="tiles" style={{ gap: 8 }}>
              <div className="tile tile--lilac">
                <span className="tile__value num" style={{ color: 'var(--purple-text)' }}>{t.avgMin}</span>
                <span className="tile__label">متوسط دقايق اليوم</span>
              </div>
              <div className="tile tile--mint">
                <span className="tile__value num" style={{ color: 'var(--teal-text)' }}>
                  {t.breaksDone}/{t.breaksPlanned}
                </span>
                <span className="tile__label">استراحات خلصت</span>
              </div>
              <div className="tile tile--peach">
                <span className="tile__value num" style={{ color: 'var(--orange-text)' }}>{t.tooClose}</span>
                <span className="tile__label">تنبيهات قرب</span>
              </div>
              <div className="tile tile--peach">
                <span className="tile__value num" style={{ color: 'var(--blue-title)' }}>{t.longestSessionMin}</span>
                <span className="tile__label">أطول مرة (دقيقة)</span>
              </div>
              {showStudies && (
                <div className="tile tile--mint">
                  <span className="tile__value num" style={{ color: 'var(--teal-text)' }}>{t.studies}</span>
                  <span className="tile__label">مذاكرة اتأكدت</span>
                </div>
              )}
              <div className="tile tile--lilac">
                <span className="tile__value num" style={{ color: 'var(--purple-text)' }}>{t.stories}</span>
                <span className="tile__label">حكايات خلصت</span>
              </div>
            </div>
          </Card>

          {tips.length > 0 && (
            <Card style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
              <h2 style={{ fontSize: 18, color: 'var(--text)', display: 'flex', alignItems: 'center', gap: 8 }}>
                <Icon3D name="flower" size={30} /> نصايح للأسبوع الجاي
              </h2>
              <ul style={{ margin: 0, paddingInlineStart: 20, display: 'flex', flexDirection: 'column', gap: 6, lineHeight: 1.6 }}>
                {tips.map((x) => (
                  <li key={x}>{x}</li>
                ))}
              </ul>
            </Card>
          )}
        </>
      )}
    </>
  )
}
