// /credits — every story's author, illustrator, translator, source and licence, and the tools used
// (Menna 2026-11-22). Reached from «المزيد» and from parent settings.
import { useEffect, useState } from 'react'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { PageHead } from '../components/PageHead.tsx'
import { StoryCredits } from '../components/StoryCredits.tsx'
import { loadStory, PACKAGE_IDS, type StoryPackage } from '../lib/storyPackage.ts'

export default function Credits() {
  const [stories, setStories] = useState<StoryPackage[] | null>(null)
  const [error, setError] = useState(false)

  useEffect(() => {
    let alive = true
    Promise.all(PACKAGE_IDS.map((id) => loadStory(id)))
      .then((s) => alive && setStories(s))
      .catch(() => alive && setError(true))
    return () => {
      alive = false
    }
  }, [])

  return (
    <ScreenShell>
      <PageHead title="حقوق الحكايات" fallback="/more" />
      <p className="muted">شكراً لكل اللي كتبوا ورسموا وترجموا الحكايات دي.</p>
      {error && <div className="card">الصفحة مش راضية تفتح دلوقتي.</div>}
      {stories?.map((s) => (
        <div key={s.id} className="card">
          <StoryCredits story={s} full />
        </div>
      ))}
      <div className="card">
        <p style={{ fontWeight: 800, color: 'var(--blue-title)' }}>لوكا ولولو</p>
        <p className="small muted">فريق لوكا (منة الله وشيماء ومنة).</p>
      </div>
    </ScreenShell>
  )
}
