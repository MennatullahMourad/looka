// «اسمع حكاية بالصوت» without a story (from «المزيد» or the library): every story, the child picks one
// (Menna 2026-11-28). Stories whose narration is not recorded yet stay in the list, greyed, so the child
// sees what is coming. A story counts as ready when at least one page has narration (story.json).
import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Mascot } from '../components/ui.tsx'
import { STORIES } from '../lib/mockData.ts'
import { count, W } from '../lib/arabicCount.ts'
import { useG } from '../lib/profile.ts'
import { isPackageId, loadStory, packageFile } from '../lib/storyPackage.ts'

const LIST = STORIES.filter((s) => !s.soon && isPackageId(s.id))

export default function AudioPicker() {
  const t = useG()
  const navigate = useNavigate()
  // id -> has narration (undefined while loading)
  const [ready, setReady] = useState<Record<string, boolean>>({})

  useEffect(() => {
    let alive = true
    LIST.forEach((s) => {
      loadStory(s.id)
        .then((p) => alive && setReady((r) => ({ ...r, [s.id]: p.pages.some((pg) => pg.audio || pg.audioGirl) })))
        .catch(() => alive && setReady((r) => ({ ...r, [s.id]: false })))
    })
    return () => {
      alive = false
    }
  }, [])

  // ready stories first, the list order otherwise
  const shown = [...LIST].sort((a, b) => Number(ready[b.id] === true) - Number(ready[a.id] === true))

  return (
    <ScreenShell nav="none" background="night">
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <button type="button" className="roundbtn roundbtn--white roundbtn--small" aria-label="رجوع" onClick={() => navigate(-1)}>
          <Icon name="back" size={22} strokeWidth={2.6} />
        </button>
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
        <Mascot pose="headphones" size={90} alt="" />
        <div>
          <h1 style={{ fontSize: 24, color: '#fff' }}>{t('اختار حكاية تسمعها', 'اختاري حكاية تسمعيها')}</h1>
          <p style={{ color: 'rgba(255,255,255,0.85)', fontWeight: 700 }}>{t('غمّض عينيك واسمع 🎧', 'غمّضي عينيكي واسمعي 🎧')}</p>
        </div>
      </div>

      <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: 10 }}>
        {shown.map((s) => {
          const ok = ready[s.id] === true
          const loading = ready[s.id] === undefined
          const body = (
            <>
              <span style={{ width: 64, height: 64, borderRadius: 14, overflow: 'hidden', flex: 'none', background: '#dfe6ff' }}>
                {s.coverImage && <img src={packageFile(s.id, s.coverImage)} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover', objectPosition: 'top' }} />}
              </span>
              <span style={{ flex: 1, display: 'flex', flexDirection: 'column', gap: 2 }}>
                <span style={{ fontWeight: 800, fontSize: 17 }}>{s.title}</span>
                <span className="small muted">{loading ? '…' : ok ? count(s.minutes, W.minute) : 'الصوت لسه بيتسجل'}</span>
              </span>
              {ok && (
                <span style={{ width: 40, height: 40, borderRadius: '50%', background: 'var(--blue)', color: '#fff', display: 'grid', placeItems: 'center', flex: 'none' }}>
                  <Icon name="play" size={18} strokeWidth={3} />
                </span>
              )}
            </>
          )
          const style = { display: 'flex', alignItems: 'center', gap: 12, padding: 10, color: 'var(--text)', textDecoration: 'none' } as const
          return (
            <li key={s.id}>
              {ok ? (
                <Link to={`/audio/${s.id}`} className="card tap" style={style}>
                  {body}
                </Link>
              ) : (
                <div className="card" style={{ ...style, opacity: 0.6 }} aria-disabled="true">
                  {body}
                </div>
              )}
            </li>
          )
        })}
      </ul>
    </ScreenShell>
  )
}
