// "العب واتعلّم" (design board: "Play & Learn"): six learning corners and Looka asking
// «جاهز لمغامرة جديدة؟». Science and geography open the matching stories in the library.
// The other four games do NOT exist yet (not in IDEA.md): they are shown with «قريباً» and
// cannot be opened, so nothing pretends to work. Icons are cut from the board (small source).
import { Link, useNavigate } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Icon3D, Mascot } from '../components/ui.tsx'
import { useG } from '../lib/profile.ts'

const CORNERS = [
  { icon: 'game-math', label: 'سحر الأرقام', bg: 'linear-gradient(180deg, #fff6dd, #ffe7b8)', to: '/library?filter=learn' },
  { icon: 'game-science', label: 'معمل العلوم', bg: 'linear-gradient(180deg, #e9faf5, #d3f1e8)', to: '/library?filter=science4' },
  { icon: 'game-puzzle', label: 'وقت البازل', bg: 'linear-gradient(180deg, #e4f3ff, #cbe6fb)', to: null },
  { icon: 'game-art', label: 'ركن الرسم', bg: 'linear-gradient(180deg, #ffeef0, #fdd9de)', to: null },
  { icon: 'game-globe', label: 'الجغرافيا', bg: 'linear-gradient(180deg, #fff8e2, #fdecc0)', to: '/library?filter=social4' },
  { icon: 'game-life', label: 'مهارات الحياة', bg: 'linear-gradient(180deg, #f1efff, #e1dbfb)', to: null },
] as const

export default function PlayLearn() {
  const t = useG()
  const navigate = useNavigate()
  return (
    <ScreenShell>
      <div className="pagehead" style={{ gridTemplateColumns: 'var(--tap) 1fr var(--tap)' }}>
        <button type="button" className="imgbtn" aria-label="رجوع" onClick={() => navigate('/home')} style={{ color: 'var(--blue-title)' }}>
          <Icon name="back" size={26} strokeWidth={2.6} />
        </button>
        <h1>العب واتعلّم</h1>
        <span />
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 14 }}>
        {CORNERS.map((c) => {
          const body = (
            <>
              <Icon3D name={c.icon} size={84} />
              <span>{c.label}</span>
              {c.to === null && (
                <span className="chip chip--purple" style={{ position: 'absolute', top: 8, insetInlineStart: 8 }}>
                  قريباً
                </span>
              )}
            </>
          )
          const style = { background: c.bg, position: 'relative' as const, minHeight: 142 }
          return c.to ? (
            <Link key={c.label} to={c.to} className="feature tap" style={style}>
              {body}
            </Link>
          ) : (
            <div key={c.label} className="feature" style={{ ...style, opacity: 0.85 }} aria-label={`${c.label}، قريباً`}>
              {body}
            </div>
          )
        })}
      </div>

      <div style={{ display: 'flex', alignItems: 'flex-end', gap: 6, marginTop: 4 }}>
        <Mascot pose="front" size={110} alt="لوكا" />
        <p className="bubble" style={{ marginBottom: 30, fontSize: 16 }}>
          {t('جاهز لمغامرة جديدة؟', 'جاهزة لمغامرة جديدة؟')}
        </p>
      </div>
    </ScreenShell>
  )
}
