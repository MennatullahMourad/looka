// OWNER: Shaimaa (story reader with eye-break page + picture questions).
// The LOOK of this screen was built by Menna's session from the design board (2026-11-03).
// Menna's session (2026-11-21) added: a right answer gives a star once (lib/kingdoms.ts), the last
// page counts a finished story (lib/todayStats.ts), and — at Menna's request, Shaimaa's part —
// real story packages (assets/stories/<id>/story.json, lib/storyPackage.ts): narration audio per
// page, picture OR text questions, and two eye breaks: close_eyes (counts; if the eye plugin sends
// `eyes_closed_ok` the child is told we saw it) and look_far (a timer only: the camera cannot tell
// where the child looks, so nothing is claimed).
import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { StoryCredits } from '../components/StoryCredits.tsx'
import { Icon3D, Mascot } from '../components/ui.tsx'
import { useEyeEvents } from '../eye/useEye.ts'
import { asset } from '../lib/asset.ts'
import { starsStore } from '../lib/kingdoms.ts'
import { onSpokenVoice } from '../lib/voice.ts'
import { readerProgress } from '../lib/readerProgress.ts'
import { MOCK_STORY } from '../lib/mockStory.ts'
import { forChild, isPackageId, loadStory, packageFile, pageText, type EyeBreak, type Speaker, type StoryPackage, type StoryPage } from '../lib/storyPackage.ts'
import { todayStats } from '../lib/todayStats.ts'
import { useG, useProfile } from '../lib/profile.ts'

const TONES = { mint: 'var(--tile-mint)', peach: 'var(--tile-peach)', lilac: 'var(--tile-lilac)' } as const
const AUTO_TURN_SECONDS = 0
const SPEAKER_NAME: Record<Exclude<Speaker, 'narrator'>, string> = { looka: 'لوكا', grandma: 'تيتة', child: 'الطفل' }

type Load = { state: 'loading' } | { state: 'error'; message: string } | { state: 'ready'; story: StoryPackage }

export default function Reader() {
  const { storyId } = useParams()
  const [load, setLoad] = useState<Load>(() => (isPackageId(storyId) ? { state: 'loading' } : { state: 'ready', story: MOCK_STORY }))

  useEffect(() => {
    if (!isPackageId(storyId)) return
    let alive = true
    loadStory(storyId)
      .then((story) => alive && setLoad({ state: 'ready', story }))
      .catch((e: unknown) => alive && setLoad({ state: 'error', message: e instanceof Error ? e.message : String(e) }))
    return () => {
      alive = false
    }
  }, [storyId])

  if (load.state === 'ready') return <StoryView key={load.story.id} story={load.story} />
  return (
    <ScreenShell nav="none" background="plain">
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 14, textAlign: 'center' }}>
        <Mascot pose={load.state === 'loading' ? 'read' : 'surprised'} size={150} alt="" />
        <p style={{ fontSize: 19, fontWeight: 800, color: 'var(--blue-title)' }}>
          {load.state === 'loading' ? 'بنفتح الحكاية…' : 'الحكاية مش راضية تفتح دلوقتي'}
        </p>
        {load.state === 'error' && <p className="small muted">{load.message}</p>}
      </div>
    </ScreenShell>
  )
}

function StoryView({ story }: { story: StoryPackage }) {
  const navigate = useNavigate()
  // an alert screen closes this one and opens it again: come back to the same page (lib/readerProgress.ts)
  const [index, setIndex] = useState(() => readerProgress.page(story.id, story.pages.length))
  useEffect(() => readerProgress.setPage(story.id, index), [story.id, index])
  const [answer, setAnswer] = useState<number | null>(null)
  const [showCredits, setShowCredits] = useState(false)
  const girl = useProfile().gender === 'girl'
  const narration = useNarration(story, girl)
  const page = story.pages[index] ?? story.pages[0]!
  const last = index === story.pages.length - 1

  const [imgSize, setImgSize] = useState<{ w: number; h: number } | null>(null)
  // a question, an eye break or the credits need the bottom of the screen: the words then go to the top
  const hasPanel = Boolean(page.question || page.eyeBreak || last)
  const [breakDone, setBreakDone] = useState(false)

  // Auto page turn (Menna 2026-11-23): 5 s after the page's narration ends — and after a right answer /
  // the eye break — the next page opens by itself. The arrow still works. Pages without audio wait for a tap.
  const ready =
    !last &&
    narration.endedPage === index &&
    (!page.question || answer === page.question.correct) &&
    (!page.eyeBreak || breakDone)
  // seconds counted by an interval while `ready`; keyed by the page so a new page starts from 0
  const readyKey = ready ? `${index}` : ''
  const [tick, setTick] = useState({ key: '', n: 0 })
  useEffect(() => {
    if (!readyKey) return
    const id = setInterval(() => setTick((t) => (t.key === readyKey ? { key: readyKey, n: t.n + 1 } : { key: readyKey, n: 1 })), 1000)
    return () => clearInterval(id)
  }, [readyKey])
  const autoLeft = readyKey ? AUTO_TURN_SECONDS - (tick.key === readyKey ? tick.n : 0) : null
  useEffect(() => {
    if (autoLeft !== null && autoLeft <= 0) go(index + 1)
  }, [autoLeft]) // eslint-disable-line react-hooks/exhaustive-deps

  function go(to: number) {
    setIndex(to)
    setAnswer(null)
    setBreakDone(false)
    narration.playPage(to) // inside the tap, so the WebView lets the audio start
  }

  function choose(i: number) {
    setAnswer(i)
    if (i === page.question!.correct) starsStore.earn('storyQuestion', `${story.id}:${index}`)
  }

  function tileStyle(i: number, tone: keyof typeof TONES): CSSProperties {
    const q = page.question!
    return {
      flex: 1,
      aspectRatio: '1',
      display: 'grid',
      placeItems: 'center',
      borderRadius: 20,
      border: answer === i ? `3px solid ${i === q.correct ? 'var(--teal)' : '#f0a3a3'}` : '3px solid #fff',
      background: TONES[tone],
      boxShadow: 'var(--shadow-card)',
      cursor: 'pointer',
    }
  }

  return (
    <ScreenShell
      nav="none"
      background="plain"
      backgroundImage={story.background ? packageFile(story.id, story.background) : undefined}
      backgroundCss={story.tint ? `linear-gradient(${story.tint[0]}, ${story.tint[1]}) fixed` : undefined}
    >
      <div className="storystage">
        <PagePicture story={story} page={page} onSize={setImgSize} />
        {/* Menna 2026-11-24: the picture fills the screen; the page's words sit in big bubbles where the
            book printed its text (textAreas), or at the bottom when the picture has no text place.
            Inside the stage so the round buttons can stay above the bands and bubbles. */}
        <PageBubbles page={page} lines={pageText(page, girl)} imgSize={imgSize} panel={hasPanel} printed={story.source.kind === 'dadd' && !story.textCleaned} />
        <button type="button" className="roundbtn roundbtn--white roundbtn--small" aria-label="رجوع" onClick={() => { readerProgress.clear(story.id); navigate('/library') }} style={{ position: 'absolute', top: 'var(--story-top)', insetInlineStart: 14 }}>
          <Icon name="back" size={22} strokeWidth={2.6} />
        </button>
        <button type="button" className="roundbtn roundbtn--small" aria-label="الصوت بس" onClick={() => {
          narration.stop()
          readerProgress.clear(story.id)
          navigate(`/audio/${story.id}?from=${index}`)
        }} style={{ position: 'absolute', top: 'var(--story-top)', insetInlineEnd: 14 }}>
          <Icon name="speaker" size={22} strokeWidth={2.4} />
        </button>
        <button type="button" className="roundbtn roundbtn--white roundbtn--small" aria-label="عن الحكاية" onClick={() => setShowCredits(true)} style={{ position: 'absolute', top: 'calc(var(--story-top) + 52px)', insetInlineStart: 14 }}>
          <Icon name="book" size={20} strokeWidth={2.4} />
        </button>
        {page.audio && (
          <button
            type="button"
            className="roundbtn roundbtn--light roundbtn--small"
            aria-label={narration.playing ? 'وقّف الصوت' : 'اسمع الصفحة'}
            onClick={() => (narration.playing ? narration.stop() : narration.playPage(index))}
            style={{ position: 'absolute', top: 'calc(var(--story-top) + 52px)', insetInlineEnd: 14 }}
          >
            <Icon name={narration.playing ? 'pause' : 'play'} size={20} strokeWidth={2.6} />
          </button>
        )}
      </div>


      <div className="storypanel">
      {page.question && (
        <div className="card" style={{ background: 'rgba(255, 248, 232, 0.95)', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 12 }}>
          <p style={{ fontSize: 17, fontWeight: 800, color: 'var(--blue-title)' }}>{forChild(page.question.prompt, page.question.promptGirl, girl)}</p>
          {page.question.options.every((o) => o.icon) ? (
            <div style={{ display: 'flex', gap: 12, width: '100%' }}>
              {page.question.options.map((o, i) => (
                <button key={i} type="button" aria-label={o.label} aria-pressed={answer === i} onClick={() => choose(i)} style={tileStyle(i, o.tone ?? 'mint')}>
                  <Icon3D name={o.icon!} size={62} />
                </button>
              ))}
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, width: '100%' }}>
              {page.question.options.map((o, i) => (
                <button key={i} type="button" aria-pressed={answer === i} onClick={() => choose(i)} style={{ ...tileStyle(i, 'mint'), aspectRatio: 'auto', minHeight: 52, padding: '10px 14px', fontSize: 17, fontWeight: 800, color: 'var(--blue-title)', fontFamily: 'inherit' }}>
                  {o.label}
                </button>
              ))}
            </div>
          )}
          <p role="status" style={{ minHeight: 26, fontWeight: 800, textAlign: 'center', color: answer === page.question.correct ? 'var(--teal-text)' : 'var(--orange-text)' }}>
            {answer === null ? '' : answer === page.question.correct ? forChild(page.question.right, page.question.rightGirl, girl) : forChild(page.question.wrong, page.question.wrongGirl, girl)}
          </p>
        </div>
      )}

      {page.eyeBreak && <EyeBreakCard key={index} spec={page.eyeBreak} girl={girl} onDone={() => setBreakDone(true)} />}

      {last && (
        <div className="card" style={{ background: 'rgba(255,255,255,0.92)' }}>
          <StoryCredits story={story} />
        </div>
      )}

      </div>

      {showCredits && (
        <div role="dialog" aria-modal="true" aria-label="عن الحكاية" onClick={() => setShowCredits(false)} style={{ position: 'fixed', inset: 0, zIndex: 40, background: 'rgba(36,44,110,0.45)', display: 'grid', placeItems: 'center', padding: 20 }}>
          <div className="card" onClick={(e) => e.stopPropagation()} style={{ width: '100%', maxWidth: 420, background: '#fff', display: 'flex', flexDirection: 'column', gap: 12 }}>
            <StoryCredits story={story} />
            <button type="button" className="btn btn--primary" onClick={() => setShowCredits(false)}>
              تمام
            </button>
          </div>
        </div>
      )}

      <div className="storybar">
      <div className="row">
        <button type="button" className="roundbtn" aria-label="الصفحة اللي فاتت" disabled={index === 0} onClick={() => go(index - 1)}>
          <Icon name="back" size={24} strokeWidth={2.8} />
        </button>
        <span className="num" style={{ fontSize: 18, color: 'var(--blue-title)' }}>
          {index + 1} / {story.pages.length}
        </span>
        <button
          type="button"
          className="roundbtn roundbtn--light"
          aria-label={last ? 'خلصت الحكاية' : 'الصفحة اللي بعدها'}
          onClick={() => {
            if (!last) return go(index + 1)
            narration.stop()
            readerProgress.clear(story.id)
            todayStats.storyFinished()
            navigate('/reward')
          }}
        >
          <Icon name="arrow" size={24} strokeWidth={2.8} />
        </button>
      </div>
      </div>
    </ScreenShell>
  )

}

/** The page picture filling the screen ("cover"), or — while the art is not made — Looka on the sky. */
function PagePicture({ story, page, onSize }: { story: StoryPackage; page: StoryPage; onSize: (s: { w: number; h: number }) => void }) {
  if (page.image) {
    return (
      <img
        src={packageFile(story.id, page.image)}
        alt="رسمة من الحكاية"
        onLoad={(e) => onSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
        style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', objectFit: 'cover', display: 'block' }}
      />
    )
  }
  return (
    <div className="screen--sky" style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', background: `center / cover url(${asset('backgrounds/sky.jpg')})` }}>
      <Mascot pose={page.placeholderPose ?? 'read'} size={190} alt="لوكا" />
    </div>
  )
}

/** Where a bubble goes on the screen, in px from the top and its height. */
type Slot = { top: number; height: number; anchor: 'top' | 'bottom' }

/**
 * The page's words in big bubbles on the picture. With textAreas (where the book printed its text, as
 * fractions of the picture's height) each area gets a bubble and the lines are shared out between them;
 * otherwise one bubble at the bottom. Each bubble shrinks its text (to 13 px) until it fits its place.
 */
function PageBubbles({ page, lines, imgSize, panel, printed }: { page: StoryPage; lines: string[]; imgSize: { w: number; h: number } | null; panel: boolean; printed: boolean }) {
  const [vp, setVp] = useState({ w: window.innerWidth, h: window.innerHeight })
  useEffect(() => {
    const on = () => setVp({ w: window.innerWidth, h: window.innerHeight })
    window.addEventListener('resize', on)
    return () => window.removeEventListener('resize', on)
  }, [])
  const TOP = 150 // under the round buttons (which sit below the phone's status bar)
  const BAR = 96 // above the page buttons
  let slots: Slot[]
  let bands: { top: number; height: number; at: 'top' | 'bottom' }[] = []
  if (printed && page.textAreas && imgSize) {
    // hide the book's printed text under a soft white band, whatever the bubbles do
    const s = Math.max(vp.w / imgSize.w, vp.h / imgSize.h)
    const oy = (vp.h - imgSize.h * s) / 2
    bands = page.textAreas.map(([a, b]) => {
      const top = Math.max(0, oy + a * imgSize.h * s)
      const bottom = Math.min(vp.h, oy + b * imgSize.h * s)
      return { top, height: bottom - top + 14, at: a === 0 ? ('top' as const) : ('bottom' as const) }
    })
  }
  if (panel) {
    slots = [{ top: TOP, height: vp.h * 0.34, anchor: 'top' }]
  } else if (page.textAreas && imgSize) {
    const s = Math.max(vp.w / imgSize.w, vp.h / imgSize.h)
    const oy = (vp.h - imgSize.h * s) / 2
    slots = page.textAreas.map(([a, b]) => {
      const y0 = oy + a * imgSize.h * s
      const y1 = oy + b * imgSize.h * s
      const top = Math.max(TOP, y0 + 4)
      const bottom = Math.min(vp.h - BAR, y1 - 4)
      // a thin strip still gets a readable bubble (at least 20% of the screen; it grows if the words need more)
      const height = Math.max(bottom - top, vp.h * 0.2)
      return a === 0 ? { top, height, anchor: 'top' as const } : { top: bottom - height, height, anchor: 'bottom' as const }
    })
  } else {
    slots = [{ top: vp.h - BAR - vp.h * 0.4, height: vp.h * 0.4, anchor: 'bottom' }]
  }
  // share the lines out by the places' heights, keeping their order
  const total = slots.reduce((t, x) => t + x.height, 0)
  const chars = lines.reduce((t, l) => t + l.length, 0)
  const groups: number[][] = slots.map(() => [])
  let acc = 0
  lines.forEach((l, i) => {
    let k = 0
    let edge = slots[0]!.height / total
    while (k < slots.length - 1 && (acc + l.length / 2) / chars > edge) edge += slots[++k]!.height / total
    groups[k]!.push(i)
    acc += l.length
  })
  return (
    <>
      {bands.map((b, k) => (
        <div key={`band-${k}`} className={`storyband storyband--${b.at}`} style={{ top: b.at === 'top' ? b.top : b.top - 14, height: b.height }} />
      ))}
      {slots.map((slot, k) =>
        groups[k]!.length === 0 ? null : (
          <FitBubble key={`${k}-${slot.top}`} slot={slot} color={page.bubble}>
            {groups[k]!.map((i) => {
              const who = page.lines[i]!.who
              if (who === 'narrator') return <p key={i} className="storybubble__narration">{lines[i]}</p>
              return (
                <p key={i} className={`storybubble__line storybubble__line--${who}`}>
                  <span className="speech__who">{SPEAKER_NAME[who]}</span> {lines[i]}
                </p>
              )
            })}
          </FitBubble>
        ),
      )}
    </>
  )
}

function FitBubble({ slot, color, children }: { slot: Slot; color?: string; children: ReactNode }) {
  const ref = useRef<HTMLDivElement | null>(null)
  useLayoutEffect(() => {
    const el = ref.current
    if (!el) return
    const fit = () => {
      let size = 19
      el.style.setProperty('--story-fs', `${size}px`)
      el.style.maxHeight = `${slot.height}px`
      while (el.scrollHeight > el.clientHeight + 1 && size > 14) {
        size -= 1
        el.style.setProperty('--story-fs', `${size}px`)
      }
      // still too long at the smallest size: let the bubble grow so no words are cut (Menna 2026-11-24, page 8)
      if (el.scrollHeight > el.clientHeight + 1) el.style.maxHeight = `${window.innerHeight * 0.62}px`
    }
    fit()
    // the app font arrives a moment later on the phone and makes the text longer (Braille page 7 was cut):
    // measure again once the fonts are ready
    let alive = true
    void document.fonts?.ready.then(() => {
      if (alive) fit()
    })
    return () => {
      alive = false
    }
  })
  const pos: CSSProperties = slot.anchor === 'top' ? { top: slot.top } : { bottom: window.innerHeight - slot.top - slot.height }
  return (
    <div ref={ref} className={`storybubble storybubble--${slot.anchor}`} style={{ ...pos, ...(color ? ({ '--bub': color } as CSSProperties) : {}) }}>
      {children}
    </div>
  )
}

/** One <audio> for the story; plays a page's narration when asked (from a tap). */
function useNarration(story: StoryPackage, girl: boolean) {
  const ref = useRef<HTMLAudioElement | null>(null)
  const [playing, setPlaying] = useState(false)
  const pageRef = useRef(-1)
  const [endedPage, setEndedPage] = useState(-1) // the page whose narration played to the end

  useEffect(() => {
    const a = new Audio()
    const off = () => setPlaying(false)
    a.addEventListener('ended', () => {
      setPlaying(false)
      setEndedPage(pageRef.current)
    })
    a.addEventListener('pause', off)
    a.addEventListener('play', () => setPlaying(true))
    ref.current = a
    return () => {
      // closed (e.g. by an alert): keep the second the narration was at, for the same page
      if (pageRef.current >= 0 && !a.ended) readerProgress.setAudio(story.id, pageRef.current, a.currentTime)
      a.pause()
      a.removeAttribute('src')
      ref.current = null
    }
  }, [story.id])

  // An alert, hint or reminder is spoken (lib/voice.ts), or LOOKA goes to the background (the phone's own overlay
  // alerts only show then): pause the narration and keep its second. It does not start again by itself; the play
  // button continues from that second (playPage -> readerProgress.takeAudio).
  useEffect(() => {
    function pauseKeep() {
      const a = ref.current
      if (!a || a.paused || a.ended || pageRef.current < 0) return
      readerProgress.setAudio(story.id, pageRef.current, a.currentTime)
      a.pause()
    }
    const onHide = () => {
      if (document.visibilityState === 'hidden') pauseKeep()
    }
    document.addEventListener('visibilitychange', onHide)
    const off = onSpokenVoice(pauseKeep)
    return () => {
      document.removeEventListener('visibilitychange', onHide)
      off()
    }
  }, [story.id])

  return {
    playing,
    endedPage,
    playPage(i: number) {
      const a = ref.current
      const p = story.pages[i]
      pageRef.current = i
      setEndedPage(-1)
      const rel = (girl && p?.audioGirl) || p?.audio
      if (!a) return
      a.pause()
      if (!rel) return
      a.src = packageFile(story.id, rel)
      const from = readerProgress.takeAudio(story.id, i) // back from an alert: continue from the same second
      if (from > 0) a.addEventListener('loadedmetadata', () => { a.currentTime = from }, { once: true })
      void a.play().catch(() => setPlaying(false))
    },
    stop() {
      ref.current?.pause()
    },
  }
}

/** close_eyes: count to N; an `eyes_closed_ok` from the eye plugin adds «شفتك مغمّض!».
 *  look_far: count to N only (the camera cannot see where the child looks). Never blocks the story. */
function EyeBreakCard({ spec, girl, onDone }: { spec: EyeBreak; girl: boolean; onDone: () => void }) {
  const t = useG()
  const [count, setCount] = useState(0)
  const [seenClosed, setSeenClosed] = useState(false)
  useEyeEvents((e) => {
    if (spec.kind === 'close_eyes' && e.type === 'eyes_closed_ok') setSeenClosed(true)
  })
  useEffect(() => {
    if (count >= spec.seconds) return
    const id = setTimeout(() => setCount((c) => c + 1), 1000)
    return () => clearTimeout(id)
  }, [count, spec.seconds])
  const done = count >= spec.seconds
  useEffect(() => {
    if (done) onDone()
  }, [done]) // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 12, background: 'linear-gradient(180deg, #4a8fe0, #2f6fd6)', color: '#fff', border: '3px solid #fff' }}>
      <Mascot pose={spec.kind === 'look_far' ? 'peek' : 'sleep'} size={76} alt="" />
      <div style={{ flex: 1 }}>
        <p style={{ fontWeight: 800, color: 'var(--yellow)' }}>استراحة عين</p>
        <p style={{ fontSize: 17, fontWeight: 800 }}>{forChild(spec.text, spec.textGirl, girl)}</p>
        <p className="num" aria-live="polite" style={{ fontSize: 30, fontWeight: 800, marginTop: 4 }}>
          {Math.min(count, spec.seconds)} / {spec.seconds}
        </p>
        {seenClosed && <p style={{ fontWeight: 800 }}>{t('شفتك مغمّض! برافو', 'شفتك مغمّضة! برافو')}</p>}
        {done && <p style={{ fontWeight: 800, marginTop: 4 }}>برافو! عينك ارتاحت</p>}
      </div>
    </div>
  )
}
