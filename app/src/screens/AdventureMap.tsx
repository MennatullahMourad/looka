// Adventure map (design board: "خريطة المغامرة"): the current kingdom's picture with the stations on
// its platforms, a balloon, and the stars pill "⭐ 12 / 60". Stations are reached with stars
// (lib/kingdoms.ts: picture questions, transitions done, parent-confirmed study; never rest alerts).
// Reached stations get the 3D check, the last reached one glows yellow with Looka, later ones are
// locked. Below: how to earn stars and the next kingdom, which opens at the end of the term if the
// target was reached.
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { BatteryIcon } from '../components/EyeBatteryBadge.tsx'
import { useEyeBattery } from '../eye/useEye.ts'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Button, Icon3D, Mascot } from '../components/ui.tsx'
import { asset } from '../lib/asset.ts'
import { KINGDOMS, STAR_RULES, starsIn, starsStore, starsToNextStation, stationsReached, useStars } from '../lib/kingdoms.ts'
import { kingdomTitle, useG, useProfile } from '../lib/profile.ts'

// Pictures are 856 x 1837 source px; the platform positions of each kingdom are in lib/kingdoms.ts.
const SRC_W = 856
const SRC_H = 1837
const pct = (v: number, of: number) => `${(v / of) * 100}%`

function useBackground(path: string, fallback: string): { url: string; fallback: boolean } {
  const [missing, setMissing] = useState<string | null>(null)
  useEffect(() => {
    const img = new Image()
    img.onerror = () => setMissing(path)
    img.src = asset(path)
  }, [path])
  return missing === path ? { url: asset(fallback), fallback: true } : { url: asset(path), fallback: false }
}

const dateText = (ms: number) => new Date(ms).toLocaleDateString('ar-EG', { day: 'numeric', month: 'long', year: 'numeric' })

export default function AdventureMap() {
  const t = useG()
  const profile = useProfile()
  const battery = useEyeBattery()
  const navigate = useNavigate()
  const state = useStars()
  useEffect(() => starsStore.check(), [])
  const kingdom = KINGDOMS[state.kingdom]!
  const next = KINGDOMS[state.kingdom + 1]
  const stars = starsIn(state)
  const reached = stationsReached(stars, kingdom) // 1..6
  const STOPS = kingdom.stops
  const current = Math.min(reached, STOPS.length) // 1-based station where Looka stands
  const done = stars >= kingdom.target ? STOPS.length : current - 1
  const toNext = starsToNextStation(stars, kingdom)
  const bg = useBackground(kingdom.background, KINGDOMS[0]!.background)

  return (
    <ScreenShell background="plain">
      <div className="pagehead">
        <button type="button" className="imgbtn" aria-label="رجوع" onClick={() => navigate('/home')} style={{ color: 'var(--blue-title)' }}>
          <Icon name="back" size={26} strokeWidth={2.6} />
        </button>
        <div style={{ textAlign: 'center' }}>
          <h1>{kingdomTitle(profile)}</h1>
          <p className="small" style={{ fontWeight: 800, color: 'var(--blue-title)', opacity: 0.8 }}>{kingdom.name}</p>
        </div>
        {battery !== null ? (
          <span aria-label={`بطارية عينينا ${battery}%`} style={{ display: 'grid', placeItems: 'center', width: 44 }}>
            <BatteryIcon level={battery} width={34} />
          </span>
        ) : (
          <span />
        )}
      </div>

      <div
        style={{
          position: 'relative',
          margin: '0 -20px',
          aspectRatio: `${SRC_W} / ${SRC_H}`,
        }}
      >
        {/* the picture on its own layer, so a temporary colour filter does not touch Looka or the icons */}
        <span
          aria-hidden="true"
          className="map-picture"
          style={{ position: 'absolute', inset: 0, backgroundImage: `url(${bg.url})`, backgroundSize: '100% 100%', filter: bg.fallback ? kingdom.tint : undefined }}
        />
        <ol style={{ listStyle: 'none', margin: 0, padding: 0 }} aria-label="المحطات">
          {STOPS.map((stop, i) => {
            const n = i + 1
            const status = n <= done ? 'done' : n === current ? 'current' : 'locked'
            const label = `${kingdom.stations[i] ?? `المحطة ${n}`}: ${status === 'done' ? 'خلصت' : status === 'current' ? t('إنت هنا', 'إنتي هنا') : 'لسه مقفولة'}`
            return (
              <li
                key={n}
                aria-label={label}
                aria-current={status === 'current' ? 'step' : undefined}
                style={{ position: 'absolute', left: pct(stop.x, SRC_W), top: pct(stop.y, SRC_H), transform: 'translate(-50%, -50%)' }}
              >
                {status === 'done' && <Icon3D name="check" size={56} />}
                {status === 'locked' && (
                  <span style={{ display: 'block', opacity: 0.9 }}>
                    <Icon3D name="lock" size={i === STOPS.length - 1 ? 52 : 44} />
                  </span>
                )}
                {status === 'current' && (
                  <span style={{ position: 'relative', display: 'block' }}>
                    <span
                      style={{
                        display: 'block',
                        width: 58,
                        height: 58,
                        borderRadius: '50%',
                        background: 'radial-gradient(circle, #fff3b0 0%, var(--yellow) 60%, #f0a91e 100%)',
                        border: '4px solid #fff',
                        boxShadow: '0 0 0 8px rgba(255, 201, 60, 0.4), 0 6px 14px rgba(0,0,0,0.2)',
                      }}
                    />
                    <span style={{ position: 'absolute', bottom: 18, insetInlineStart: 34 }}>
                      <Mascot pose="wave" size={86} alt="" />
                    </span>
                    <span
                      style={{
                        position: 'absolute',
                        top: 64,
                        left: '50%',
                        transform: 'translateX(-50%)',
                        whiteSpace: 'nowrap',
                        fontSize: 13,
                        fontWeight: 800,
                        color: 'var(--gold-text)',
                        background: '#fff8dc',
                        borderRadius: 999,
                        padding: '1px 10px',
                        boxShadow: 'var(--shadow-card)',
                      }}
                    >
                      {t('إنت هنا', 'إنتي هنا')}
                    </span>
                  </span>
                )}
              </li>
            )
          })}
        </ol>

        <span
          style={{
            position: 'absolute',
            bottom: 12,
            left: '50%',
            transform: 'translateX(-50%)',
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            padding: '4px 14px',
            borderRadius: 999,
            background: 'rgba(255,255,255,0.92)',
            boxShadow: 'var(--shadow-card)',
            fontWeight: 800,
            color: 'var(--blue-title)',
          }}
        >
          <Icon3D name="star" size={22} />
          <span className="num">
            {stars} / {kingdom.target}
          </span>
        </span>
      </div>

      {bg.fallback && (
        <p className="muted small" style={{ textAlign: 'center' }}>
          رسمة المملكة دي لسه بتترسم، دي رسمة مؤقتة.
        </p>
      )}

      {state.justOpened === state.kingdom && (
        <div className="card" role="status" style={{ display: 'flex', alignItems: 'center', gap: 12, background: '#fff8dc' }}>
          <Mascot pose="love" size={70} alt="" />
          <div style={{ flex: 1 }}>
            <p style={{ fontSize: 18, fontWeight: 800, color: 'var(--gold-text)' }}>مملكة جديدة اتفتحت!</p>
            <p className="muted">{t('برافو! جمعت النجوم وخلّصت الترم. أهلاً بيك في', 'برافو! جمعتي النجوم وخلّصتي الترم. أهلاً بيكي في')} {kingdom.name}.</p>
          </div>
          <Button variant="yellow" onClick={() => starsStore.seenOpening()}>
            يلا!
          </Button>
        </div>
      )}

      <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 4 }}>
        <Icon3D name="flag" size={44} />
        <div style={{ flex: 1 }}>
          <p style={{ fontSize: 13, fontWeight: 800, color: 'var(--teal)' }}>المحطة الجاية</p>
          <p style={{ fontSize: 16, fontWeight: 800, lineHeight: 1.35 }}>
            {toNext === null ? t('وصلت القلعة! استنى آخر الترم.', 'وصلتي القلعة! استني آخر الترم.') : `${t('محتاج', 'محتاجة')} ${toNext} ${toNext === 1 ? 'نجمة' : 'نجوم'} كمان`}
          </p>
          <p className="muted" style={{ fontSize: 14, lineHeight: 1.6 }}>
            ⭐ {STAR_RULES.storyQuestion} لكل سؤال صح في حكاية · ⭐ {STAR_RULES.transitionDone} {t('لما تخلّص', 'لما تخلّصي')} راحة المذاكرة أو النوم · ⭐ {STAR_RULES.parentConfirmedStudy} لما ماما أو بابا يأكّدوا {t('إنك ذاكرت', 'إنك ذاكرتي')}
          </p>
        </div>
      </div>

      {next && (
        <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <Icon3D name="lock" size={44} />
          <div style={{ flex: 1 }}>
            <p style={{ fontSize: 13, fontWeight: 800, color: 'var(--purple-text)' }}>المملكة الجاية</p>
            <p style={{ fontSize: 16, fontWeight: 800 }}>{next.name}</p>
            <p className="muted" style={{ fontSize: 14 }}>
              بتتفتح آخر الترم ({dateText(state.termEndsAt)}) لو {t('جمعت', 'جمعتي')} {kingdom.target} نجمة. معاك {stars}.
            </p>
          </div>
        </div>
      )}
    </ScreenShell>
  )
}
