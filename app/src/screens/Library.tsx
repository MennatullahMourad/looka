// Story library (design board: "القصص"): title with back + search, filter pills, story rows.
// Stories and the suggestion text are mock data.
import { useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { StoryRow } from '../components/StoryCard.tsx'
import { Mascot } from '../components/ui.tsx'
import { useEyeState } from '../eye/useEye.ts'
import { filterStories, LIBRARY_FILTERS, STORIES, type LibraryFilter } from '../lib/mockData.ts'
import { HIGH_LOAD } from '../lib/useTransition.ts'
import { useG } from '../lib/profile.ts'

export default function Library() {
  const t = useG()
  const navigate = useNavigate()
  // ?filter=science4 (from the play-and-learn page) preselects a filter
  const [params] = useSearchParams()
  const asked = LIBRARY_FILTERS.find((f) => f.id === params.get('filter'))?.id
  const [filter, setFilter] = useState<LibraryFilter>(asked ?? 'all')
  const shown = filterStories(STORIES, filter)
  const state = useEyeState()
  // not in the board: shown only when the eyes worked a lot today (IDEA.md: high load -> audio only)
  const tired = state?.reliable === true && state.visualLoad >= HIGH_LOAD

  return (
    <ScreenShell>
      <div className="pagehead">
        <button type="button" className="imgbtn" aria-label="رجوع" onClick={() => navigate('/home')} style={{ color: 'var(--blue-title)' }}>
          <Icon name="back" size={26} strokeWidth={2.6} />
        </button>
        <h1>الحكايات</h1>
        {/* search is not built yet: shown like the board, disabled */}
        <button type="button" className="imgbtn" aria-label="بحث (قريب)" disabled style={{ color: 'var(--blue-title)', opacity: 0.6 }}>
          <Icon name="search" size={24} strokeWidth={2.6} />
        </button>
      </div>

      <div className="chips" role="group" aria-label="نوع الحكايات">
        {LIBRARY_FILTERS.map((f) => (
          <button key={f.id} type="button" className="chipbtn" aria-pressed={filter === f.id} onClick={() => setFilter(f.id)}>
            {f.label}
          </button>
        ))}
      </div>

      {tired && (
      <Link to="/audio" className="card tap" style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '8px 14px', background: 'rgba(238, 232, 255, 0.9)', color: 'var(--text)', textDecoration: 'none' }}>
        <Mascot pose="headphones" size={60} alt="لوكا لابسة سماعات" />
        <div style={{ flex: 1 }}>
          <p style={{ fontSize: 14, fontWeight: 800, color: 'var(--purple-text)' }}>لوكا بتقترح</p>
          <p style={{ fontSize: 15, fontWeight: 600, lineHeight: 1.35 }}>{t('عينك اشتغلت كتير النهارده، تعالى نسمع حكاية بالصوت بس', 'عينك اشتغلت كتير النهارده، تعالي نسمع حكاية بالصوت بس')}</p>
        </div>
      </Link>
      )}

      <div className="stack" style={{ gap: 12 }}>
        {shown.map((s) => (
          <StoryRow key={s.id} story={s} />
        ))}
      </div>
      {shown.length === 0 && <p className="muted">مفيش حكايات هنا لسه.</p>}
    </ScreenShell>
  )
}
