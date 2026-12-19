// Child home (design board: "الرئيسية"): avatar + «أهلاً يا …!» + settings, the painted
// "العب واتعلّم" card, and four tiles (stories, map, study time, sleep time).
// One addition to the board on purpose: a small live eye chip under the greeting, because
// watching the eyes is what LOOKA is for (CONTRACT: no judgement when the reading is not reliable).
import { Link } from 'react-router-dom'
import { GlassesCheck } from '../components/GlassesCheck.tsx'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { EyeBatteryCard, EyeBatteryChip } from '../components/EyeBatteryBadge.tsx'
import { StudyClaimCard } from '../components/StudyClaimCard.tsx'
import { Icon3D, Mascot } from '../components/ui.tsx'
import { CONFIDENCE_CHILD, confidenceOf, useCalibrated } from '../eye/confidence.ts'
import { useEyeBattery, useEyeState } from '../eye/useEye.ts'
import { asset } from '../lib/asset.ts'
import { displayName, g, useProfile } from '../lib/profile.ts'
import { useTransition } from '../lib/useTransition.ts'

export default function Home() {
  const state = useEyeState()
  const profile = useProfile()
  const t = (boy: string, girl: string) => g(profile, boy, girl)
  const reliable = state?.reliable === true
  const distance = reliable ? state.distanceCm : null
  const battery = useEyeBattery()
  const conf = confidenceOf(state, useCalibrated())
  const { phase } = useTransition(5000)
  const sleepSoon = phase.phase === 'dim' && phase.kind === 'sleep'

  return (
    <ScreenShell>
      <GlassesCheck />
      <header style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <span
          style={{
            flex: 'none',
            width: 56,
            height: 56,
            borderRadius: '50%',
            overflow: 'hidden',
            background: '#e6f4ff',
            border: '3px solid #fff',
            boxShadow: 'var(--shadow-card)',
            display: 'grid',
            placeItems: 'center',
          }}
        >
          <Mascot pose="question" size={60} alt="" />
        </span>
        <div style={{ flex: 1 }}>
          <h1 style={{ fontSize: 23, lineHeight: 1.25 }}>أهلاً يا {displayName(profile)}!</h1>
          <p style={{ fontSize: 14, fontWeight: 700, color: 'var(--blue-title)', opacity: 0.85 }}>{t('تحب تعمل إيه النهارده؟', 'تحبي تعملي إيه النهارده؟')}</p>
        </div>
        <Link to="/more" aria-label="المزيد" style={{ color: 'var(--blue-title)', display: 'grid', placeItems: 'center', width: 44, height: 44 }}>
          <Icon name="gear" size={28} strokeWidth={2.2} />
        </Link>
      </header>

      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: -8 }}>
        {/* not_sure (uncalibrated distance): no chip on the child screen (Menna, Dec 19); parent screens unchanged */}
        {conf !== 'not_sure' && (
          <span className={`pill ${conf === 'confident' ? 'pill--ok' : 'pill--unsure'}`} style={{ fontSize: 13, padding: '3px 10px' }} role="status">
            <Icon name="eye" size={16} strokeWidth={2.2} />
            {conf === 'confident' ? (
              <span>
                عينك مرتاحة · <span className="num">{distance === null ? '–' : Math.round(distance)}</span> سم
              </span>
            ) : (
              CONFIDENCE_CHILD[conf]
            )}
          </span>
        )}
        {battery !== null && <EyeBatteryChip level={battery} />}
      </div>
      {battery !== null && <EyeBatteryCard level={battery} sleepSoon={sleepSoon} />}

      {/* the painted card: the sky picture with Looka flying in front of it */}
      <Link
        to="/play"
        className="tap hero-card"
        style={{
          position: 'relative',
          display: 'flex',
          alignItems: 'stretch',
          minHeight: 200,
          borderRadius: 26,
          overflow: 'hidden',
          border: '3px solid #fff',
          boxShadow: 'var(--shadow-float)',
          backgroundImage: `linear-gradient(180deg, rgba(255,255,255,0) 55%, rgba(210,240,200,0.55) 100%), url(${asset('backgrounds/sky.jpg')})`,
          backgroundSize: 'cover',
          backgroundPosition: 'center 62%',
          textDecoration: 'none',
        }}
      >
        <span style={{ position: 'relative', zIndex: 1, flex: 1, padding: '20px 18px 16px', display: 'flex', flexDirection: 'column', gap: 6 }}>
          <span style={{ fontSize: 30, fontWeight: 800, color: 'var(--blue-title)', lineHeight: 1.15, textShadow: '0 2px 0 rgba(255,255,255,0.8)' }}>
            العب
            <br />
            واتعلّم
          </span>
          <span style={{ fontSize: 14, fontWeight: 700, color: 'var(--blue-title)', maxWidth: 140, textShadow: '0 1px 0 rgba(255,255,255,0.8)' }}>
            حكايات وألعاب ومغامرات كتير!
          </span>
          <span
            style={{
              marginTop: 'auto',
              alignSelf: 'flex-end',
              width: 42,
              height: 42,
              borderRadius: '50%',
              background: 'var(--teal)',
              color: '#fff',
              border: '3px solid #fff',
              display: 'grid',
              placeItems: 'center',
              boxShadow: '0 3px 8px rgba(0,0,0,0.15)',
            }}
          >
            <Icon name="arrow" size={20} strokeWidth={3} />
          </span>
        </span>
        <span style={{ position: 'relative', zIndex: 1, alignSelf: 'flex-end', marginInlineEnd: -4 }}>
          <Mascot pose="stop" size={185} alt="لوكا بتطير" />
        </span>
      </Link>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 14 }}>
        <Link to="/library" className="feature feature--mint tap">
          <Icon3D name="book" size={80} />
          الحكايات
        </Link>
        <Link to="/map" className="feature feature--sky tap">
          <Icon3D name="map" size={80} />
          خريطة المغامرة
        </Link>
        <Link to="/transition" className="feature feature--peach tap">
          <Icon3D name="books" size={80} />
          وقت المذاكرة
        </Link>
        <Link to="/transition" className="feature feature--lilac tap">
          <Icon3D name="moon" size={80} />
          وقت النوم
        </Link>
      </div>

      <StudyClaimCard />
    </ScreenShell>
  )
}
