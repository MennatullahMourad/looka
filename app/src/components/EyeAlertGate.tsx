// Mounted once inside the router (see App.tsx). Since T5 (Menna 2026-11-28) it follows `eyeNudge` — what the
// alert policy (eye/alertPolicy.ts; Android: AlertPolicy.kt) decided — and opens / closes the in-app alert
// screens (eye/alertRouting.ts nudgeView). Renders the small banner itself: hints (5 s, spoken) and praise.
// too_close's hint is "Looka in the corner" (decision 2026-11-28): Looka + her line in a bottom corner, the
// screen stays usable (touches pass through), until the full screen opens or the child moves back.
import { useEffect, useRef, useState } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { POLICY, type NudgeSignal } from '../eye/alertPolicy.ts'
import { AUTO_OPENED_STATE, isAutoOpened, nudgeView, TOO_CLOSE_PATH } from '../eye/alertRouting.ts'
import { mockEye } from '../eye/client.ts'
import { speakHintLine } from '../eye/hintLine.ts'
import { useEyeNudges } from '../eye/useEye.ts'
import { HINT_TEXT, PRAISE_TEXT } from '../lib/alertContent.ts'
import { lineFor, pickVariant, variantsOf } from '../lib/alertLines.ts'
import { useProfile } from '../lib/profile.ts'
import { playVoice, stopVoice, whenVoiceEnds } from '../lib/voice.ts'
import { Mascot } from './ui.tsx'

const BANNER_MS = 5000
const CORNER_MAX_MS = POLICY.hintMaxMs // safety: the corner goes away even if no full / close nudge comes

export function EyeAlertGate() {
  const navigate = useNavigate()
  const { pathname, state } = useLocation()

  const girl = useProfile().gender === 'girl'
  const [bannerAt, setBannerAt] = useState<number | null>(null)
  const [banner, setBanner] = useState<{ text: string; praise: boolean }>({ text: '', praise: false })
  const [corner, setCorner] = useState<{ text: string; at: number } | null>(null)

  // The too_close alert closes after its spoken sentence, not in the middle of it (Menna, Dec 19). While it waits
  // for the voice, `pending` can cancel (a new nudge, the child closed the screen) or finish at once.
  const pathRef = useRef(pathname)
  pathRef.current = pathname
  const pending = useRef<{ cancel: () => void; finish: () => void } | null>(null)

  function showBanner(text: string, praise: boolean, clip: string | null) {
    setBanner({ text, praise })
    setBannerAt(Date.now())
    if (clip) playVoice(clip)
  }

  // useEyeNudges always calls the latest callback, so `pathname` and `state` are current.
  useEyeNudges((nudge) => {
    // a waiting close is dropped by any other nudge (a hint finishes it first, so no alert is left behind)
    if (pending.current && nudge.action !== 'close') {
      const p = pending.current
      p.cancel()
      if (nudge.action === 'hint') p.finish()
    }
    // any next step of too_close (full screen, close, break) ends Looka-in-the-corner
    if (nudge.action !== 'hint' && corner !== null) setCorner(null)
    const view = nudgeView(nudge, pathname, isAutoOpened(state))
    if (view?.kind === 'open') navigate(view.to, { state: AUTO_OPENED_STATE, replace: view.replace })
    else if (view?.kind === 'close') {
      pending.current?.cancel()
      const praise = view.praise
      const finish = () => {
        pending.current = null
        if (pathRef.current !== TOO_CLOSE_PATH) return // the child already left this screen
        stopVoice()
        navigate(-1)
        if (praise) showBanner(girl ? PRAISE_TEXT.girl : PRAISE_TEXT.boy, true, null) // praise voice: to record
      }
      // the child moved back: wait for the sentence being spoken (a lost camera, praise=false, closes at once)
      if (praise) {
        let stopWaiting = () => {}
        pending.current = {
          cancel: () => { stopWaiting(); pending.current = null },
          finish: () => { stopWaiting(); finish() },
        }
        stopWaiting = whenVoiceEnds(finish) // nothing playing: finish() runs right here
      } else finish()
    } else if (view?.kind === 'hint' && view.signal === 'too_close') {
      const t = HINT_TEXT.too_close
      setCorner({ text: girl ? t.girl : t.boy, at: Date.now() })
      // Android: the policy is Kotlin's and has no plugin call for this yet (PROJECT.md open item)
      speakHintLine(mockEye, hintClip('too_close', girl))
    } else if (view?.kind === 'hint') {
      const t = HINT_TEXT[view.signal]
      showBanner(girl ? t.girl : t.boy, false, hintClip(view.signal, girl))
    }
  })

  // Menna 2026-11-24: an alert open inside LOOKA kept counting after the child left for YouTube, where the
  // phone's own overlay alert came too — two alerts at once. When LOOKA goes to the background, close the
  // in-app alert it opened by itself (the overlay takes over outside LOOKA) and stop its voice.
  const autoOpen = isAutoOpened(state)
  useEffect(() => {
    if (!autoOpen) return
    const onHide = () => {
      if (document.visibilityState === 'hidden') {
        stopVoice()
        navigate(-1)
      }
    }
    document.addEventListener('visibilitychange', onHide)
    return () => document.removeEventListener('visibilitychange', onHide)
  }, [autoOpen, navigate])

  useEffect(() => {
    if (bannerAt === null) return
    const id = setTimeout(() => setBannerAt(null), BANNER_MS)
    return () => clearTimeout(id)
  }, [bannerAt])

  useEffect(() => {
    if (corner === null) return
    const id = setTimeout(() => setCorner(null), CORNER_MAX_MS)
    return () => clearTimeout(id)
  }, [corner])

  return (
    <>
      {corner !== null && (
        <div
          role="status"
          aria-live="polite"
          style={{
            position: 'fixed', bottom: 96, insetInlineEnd: 10, zIndex: 50, pointerEvents: 'none',
            display: 'flex', alignItems: 'flex-end', gap: 4, maxWidth: 'min(78vw, 320px)',
            animation: 'looka-corner-in 280ms ease-out',
          }}
        >
          <span
            style={{
              marginBottom: 54, padding: '8px 12px', borderRadius: '18px 18px 18px 4px', background: 'rgba(255,255,255,0.97)',
              border: '2px solid var(--orange-text)', boxShadow: 'var(--shadow-card)', color: 'var(--blue-title)', fontWeight: 800, fontSize: 17,
            }}
          >
            {corner.text}
          </span>
          <Mascot pose="stop" size={104} alt="" />
        </div>
      )}
      {bannerAt !== null && (
        <div
          role="status"
          onClick={() => setBannerAt(null)}
          style={{
            position: 'fixed', top: 12, insetInline: 12, zIndex: 50, display: 'flex', alignItems: 'center', gap: 10,
            padding: '8px 14px', borderRadius: 20, background: 'rgba(255,255,255,0.97)', boxShadow: 'var(--shadow-card)',
            border: '2px solid var(--teal)', color: 'var(--blue-title)', fontWeight: 800, fontSize: 18,
          }}
        >
          <Mascot pose={banner.praise ? 'happy' : 'think'} size={44} alt="" />
          <span>{banner.text}</span>
        </div>
      )}
    </>
  )
}

/** A spoken variant for the hint, without the ones that talk about a countdown (the banner has none). */
function hintClip(signal: NudgeSignal, girl: boolean): string {
  const ok = variantsOf(signal).filter((id) => !lineFor(id, girl).includes('العدّاد'))
  return ok.length ? ok[Math.floor(Math.random() * ok.length)]! : pickVariant(signal)
}
