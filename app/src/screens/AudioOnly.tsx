// Audio-only mode (design board: "Audio Only Mode"; IDEA.md Part 3: tired eyes → listen with the eyes
// closed). Night sky, Looka asleep, and the story's real narration played page after page.
// Route: /audio/:storyId?from=<page index> (from the reader's «الصوت بس» button, so the story goes on
// where the child was). /audio alone is the story picker (AudioPicker.tsx).
// Fix 2026-11-28 (Menna, demo note "the voice-only option does not work"): it was a mock bar with no sound.
import { useEffect, useRef, useState } from 'react'
import { useNavigate, useParams, useSearchParams } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Mascot } from '../components/ui.tsx'
import { useG, useProfile } from '../lib/profile.ts'
import { isPackageId, loadStory, packageFile, type StoryPackage } from '../lib/storyPackage.ts'

/** the library's suggestion opens this story (it has narration for every page) */
const DEFAULT_STORY = 'looka-origin'

/** page indexes that have narration for this child, in order */
function audioPages(story: StoryPackage, girl: boolean): { index: number; src: string }[] {
  const out: { index: number; src: string }[] = []
  story.pages.forEach((p, index) => {
    const rel = (girl && p.audioGirl) || p.audio
    if (rel) out.push({ index, src: packageFile(story.id, rel) })
  })
  return out
}

export default function AudioOnly() {
  const t = useG()
  const navigate = useNavigate()
  const { storyId } = useParams()
  const [params] = useSearchParams()
  const girl = useProfile().gender === 'girl'
  const id = isPackageId(storyId) ? storyId : DEFAULT_STORY
  const from = Math.max(0, Number(params.get('from')) || 0)

  const [story, setStory] = useState<StoryPackage | null>(null)
  const [failed, setFailed] = useState(false)
  const [track, setTrack] = useState(0) // position in the audioPages list
  const [playing, setPlaying] = useState(false)
  const [done, setDone] = useState(false)
  const audio = useRef<HTMLAudioElement | null>(null)

  useEffect(() => {
    let alive = true
    loadStory(id)
      .then((s) => alive && setStory(s))
      .catch(() => alive && setFailed(true))
    return () => {
      alive = false
    }
  }, [id])

  const tracks = story ? audioPages(story, girl) : []
  const startTrack = Math.max(0, tracks.findIndex((x) => x.index >= from))

  // one <audio>; when a page ends the next page's narration starts
  useEffect(() => {
    if (!story) return
    const list = audioPages(story, girl)
    if (list.length === 0) return
    const a = new Audio()
    audio.current = a
    let i = Math.max(0, list.findIndex((x) => x.index >= from))
    const playAt = (k: number) => {
      i = k
      setTrack(k)
      a.src = list[k]!.src
      void a.play().catch(() => setPlaying(false)) // a blocked autoplay waits for the play button
    }
    a.addEventListener('play', () => setPlaying(true))
    a.addEventListener('pause', () => setPlaying(false))
    a.addEventListener('ended', () => {
      if (i + 1 < list.length) playAt(i + 1)
      else {
        setPlaying(false)
        setDone(true)
      }
    })
    playAt(i)
    return () => {
      a.pause()
      a.removeAttribute('src')
      audio.current = null
    }
  }, [story, girl, from])

  function toggle() {
    const a = audio.current
    if (!a) return
    if (done) {
      setDone(false)
      a.src = tracks[startTrack]!.src
      setTrack(startTrack)
      void a.play().catch(() => setPlaying(false))
    } else if (a.paused) void a.play().catch(() => setPlaying(false))
    else a.pause()
  }

  const total = tracks.length
  const progress = total ? (done ? 1 : (track + 1) / total) : 0

  return (
    <ScreenShell nav="none" background="night">
      <div style={{ display: 'flex', justifyContent: 'flex-start' }}>
        <button type="button" className="roundbtn roundbtn--white roundbtn--small" aria-label="رجوع" onClick={() => navigate(-1)}>
          <Icon name="back" size={22} strokeWidth={2.6} />
        </button>
      </div>
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 18, textAlign: 'center' }}>
        <svg aria-hidden="true" viewBox="0 0 200 120" width="240">
          <circle cx="150" cy="40" r="30" fill="#FFE9A8" />
          <circle cx="164" cy="30" r="27" fill="#5E4BC2" />
          <circle cx="30" cy="30" r="2.5" fill="#fff" />
          <circle cx="70" cy="70" r="2" fill="#fff" />
          <circle cx="100" cy="20" r="2.5" fill="#fff" />
          <path d="M50 40 l3 7 7 3 -7 3 -3 7 -3 -7 -7 -3 7 -3z" fill="#FFC93C" />
        </svg>
        <Mascot pose="sleep" size={190} alt="لوكا نايمة على القمر" />
        <div className="panel" style={{ background: 'rgba(255,255,255,0.95)' }}>
          {failed || (story && total === 0) ? (
            <>
              <h1 style={{ fontSize: 22 }}>الحكاية دي لسه مالهاش صوت</h1>
              <p className="muted">{t('جرّب حكاية تانية من المكتبة.', 'جرّبي حكاية تانية من المكتبة.')}</p>
            </>
          ) : (
            <>
              <h1 style={{ fontSize: 22 }}>{story ? story.title : 'بنجهّز الحكاية…'}</h1>
              <p className="muted">
                {done
                  ? 'خلصت الحكاية، تصبح على خير 🌙'
                  : t('غمّض عينيك واسترخى، والحكاية هتكمّل بالصوت.', 'غمّضي عينيكي واسترخي، والحكاية هتكمّل بالصوت.')}
              </p>
              <div style={{ width: '100%', height: 8, borderRadius: 999, background: '#e3e8f3', overflow: 'hidden' }} aria-hidden="true">
                <div style={{ width: `${progress * 100}%`, height: '100%', background: 'var(--blue)', borderRadius: 999, transition: 'width .4s' }} />
              </div>
              {total > 0 && <p className="small muted">صفحة {tracks[track]!.index + 1} من {story!.pages.length}</p>}
              <button type="button" className="roundbtn" aria-label={playing ? 'إيقاف مؤقت' : 'تشغيل'} onClick={toggle} disabled={!story}>
                <Icon name={playing ? 'pause' : 'play'} size={24} strokeWidth={3} />
              </button>
            </>
          )}
        </div>
      </div>
    </ScreenShell>
  )
}
