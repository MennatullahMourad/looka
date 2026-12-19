// Reward (design board: "المكافأة"): the treasure chest on a floating island, "برافو!", a star,
// and "شوف الخريطة". The board shows "+20" stars; what earns stars is not decided yet
// (PROJECT.md 2026-11-03, semester kingdoms), so no number is shown.
import { useNavigate } from 'react-router-dom'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Icon3D, LinkButton, Mascot } from '../components/ui.tsx'
import { useG } from '../lib/profile.ts'

export default function Reward() {
  const t = useG()
  const navigate = useNavigate()
  return (
    <ScreenShell nav="none">
      <div style={{ display: 'flex', justifyContent: 'flex-start' }}>
        <button type="button" className="imgbtn" aria-label="قفل" onClick={() => navigate('/home')}>
          <Icon3D name="btn-close" size={40} />
        </button>
      </div>
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 4 }}>
        <div style={{ position: 'relative', display: 'grid', placeItems: 'center' }}>
          <span style={{ position: 'absolute', top: -6, insetInlineStart: -26 }}>
            <Icon3D name="star" size={40} />
          </span>
          <span style={{ position: 'absolute', top: 30, insetInlineEnd: -30 }}>
            <Icon3D name="star" size={30} />
          </span>
          {/* Menna 2026-11-28: the island icon was 83 px stretched to 210 (blurry); Looka holding a
              star (407 px source) stands next to the chest instead */}
          <div style={{ display: 'flex', alignItems: 'flex-end', gap: 0 }}>
            <Mascot pose="star" size={200} alt="لوكا ماسكة نجمة" />
            <span style={{ marginInlineStart: -30 }}>
              <Icon3D name="chest" size={150} alt="صندوق الكنز" />
            </span>
          </div>
        </div>
        <div className="panel" style={{ marginTop: -10 }}>
          <h1>{t('برافو عليك!', 'برافو عليكي!')}</h1>
          <p className="muted">{t('خلّصت مغامرة النهارده', 'خلّصتي مغامرة النهارده')}</p>
          <p style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 800, color: 'var(--gold-text)' }}>
            <Icon3D name="star" size={34} />
            المكافأة الكبيرة نشاط حلو بعيد عن الشاشة
          </p>
          <LinkButton to="/map" variant="blue" block>
            {t('شوف الخريطة', 'شوفي الخريطة')}
          </LinkButton>
        </div>
      </div>
    </ScreenShell>
  )
}
