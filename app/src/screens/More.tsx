// «المزيد» (child tab), list style like a phone's settings (Menna 2026-11-28): the parent page, listening,
// the schedule, credits, «عن لوكا» (the only place that says LOOKA is not a medical device) and the team card.
// Screen previews and demo tools are in parent settings → «للتجربة», behind the PIN.
import { Link } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { PageHead } from '../components/PageHead.tsx'
import { Icon3D, Mascot } from '../components/ui.tsx'
import pkg from '../../package.json'
import { theme, useNight, useThemeMode } from '../lib/theme.ts'

type Row = { to: string; icon: Parameters<typeof Icon>[0]['name']; label: string }
const ROWS: Row[] = [
  { to: '/parent', icon: 'user', label: 'صفحة ولي الأمر' },
  { to: '/audio', icon: 'headphones', label: 'اسمع حكاية بالصوت' },
  { to: '/transition', icon: 'clock', label: 'مواعيدي' },
  { to: '/credits', icon: 'book', label: 'حقوق الحكايات' },
  { to: '/privacy', icon: 'lock', label: 'الخصوصية' },
  { to: '/lab', icon: 'grid', label: 'التجارب والعرض' },
  { to: '/calibrate', icon: 'eye', label: 'معايرة المسافة' },
]

export default function More() {
  const night = useNight()
  const auto = useThemeMode() === 'auto'
  return (
    <ScreenShell>
      <PageHead title="المزيد" fallback="/home" always />

      <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <Mascot pose="wave" size={56} alt="" />
        <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
          <p dir="rtl" style={{ fontSize: 18, fontWeight: 800, color: 'var(--blue-title)' }}>لوكا - <bdi>Looka</bdi></p>
          <button
            type="button"
            dir="rtl"
            className="small"
            onClick={() => document.getElementById('looka-team')?.scrollIntoView({ behavior: 'smooth', block: 'center' })}
            style={{ background: 'none', border: 0, padding: 0, color: 'var(--muted)', fontFamily: 'inherit', textAlign: 'start', cursor: 'pointer' }}
          >
            من أم الدنيا، لكل الدنيا 🇪🇬
          </button>
        </div>
      </div>

      <div className="card" style={{ padding: 0, overflow: 'hidden' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '14px 16px' }}>
          <Icon3D name="moon" size={26} />
          <p style={{ flex: 1, fontWeight: 700, fontSize: 17, opacity: auto ? 0.5 : 1 }}>الوضع الليلي</p>
          <button
            type="button" role="switch" aria-checked={night} aria-label="الوضع الليلي" className="switch"
            disabled={auto} style={{ opacity: auto ? 0.5 : 1 }}
            onClick={() => theme.setNight(!night)}
          />
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: '12px 16px', borderTop: '1px solid var(--border)' }}>
          <p style={{ flex: 1, fontWeight: 700, fontSize: 15 }}>
            تلقائي بعد المغرب
            <span className="small muted" style={{ display: 'block', fontWeight: 400 }}>يغمّق لوحده من المغرب لحد الصبح</span>
          </p>
          <button
            type="button" role="switch" aria-checked={auto} aria-label="الوضع الليلي تلقائي" className="switch"
            onClick={() => theme.setMode(auto ? (night ? 'night' : 'day') : 'auto')}
          />
        </div>
      </div>

      <nav className="card" style={{ padding: 0, overflow: 'hidden' }} aria-label="المزيد">
        {ROWS.map((r, i) => (
          <Link
            key={r.to}
            to={r.to}
            className="tap"
            style={{
              display: 'flex', alignItems: 'center', gap: 12, padding: '14px 16px', color: 'var(--text)', textDecoration: 'none',
              borderTop: i === 0 ? 'none' : '1px solid var(--border)', fontWeight: 700, fontSize: 17,
            }}
          >
            <span style={{ color: 'var(--blue-title)', display: 'grid' }}><Icon name={r.icon} size={22} /></span>
            <span style={{ flex: 1 }}>{r.label}</span>
            <span style={{ color: 'var(--muted)', display: 'grid', transform: 'scaleX(-1)' }}><Icon name="chevron" size={18} /></span>
          </Link>
        ))}
      </nav>

      <section className="card" style={{ display: 'flex', flexDirection: 'column', gap: 6 }} aria-label="عن لوكا">
        <h2 style={{ fontSize: 17, color: 'var(--text)' }}>عن لوكا</h2>
        <p className="small muted" style={{ lineHeight: 1.7 }}>
          لوكا بتساعد طفلك يحافظ على عينيه وهو بيستخدم الموبايل. لوكا مش جهاز طبي، وأرقامها تقريبية ومش تشخيص.
        </p>
      </section>

      {/* Lines mixing Arabic with "LOOKA" are forced RTL so they start from the right. */}
      <section id="looka-team" className="card" style={{ display: 'flex', flexDirection: 'column', gap: 8, textAlign: 'center' }} aria-label="من أم الدنيا، لكل الدنيا">
        <h2 dir="rtl" style={{ fontSize: 17, color: 'var(--blue-title)' }}>من أم الدنيا، لكل الدنيا 🇪🇬🌍</h2>
        <p dir="rtl" className="small" style={{ lineHeight: 1.8, color: 'var(--text)' }}>
          <bdi>LOOKA</bdi> بدأت حلم صغير في مصر، وكبرت بالشغف والمجهود.
          عملناها عشان تبقى صاحبة لكل طفل، تخلّي طفولته أحلى وعينيه أأمن.
          بدأناها بإيدينا هنا، وحلمنا إن أثرها يوصل لكل طفل في العالم.{'\u00a0'}💜
        </p>
        <p dir="rtl" style={{ fontWeight: 700, color: 'var(--text)', fontSize: 15 }}>
          منة الله مراد · شيماء منصور · منة أبو الخير
        </p>
        <p dir="ltr" className="small muted" style={{ fontStyle: 'italic' }}>Made in Egypt, for the world.</p>
        <p dir="rtl" className="small muted">الإصدار {pkg.version}</p>
      </section>
    </ScreenShell>
  )
}
