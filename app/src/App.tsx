import { useEffect } from 'react'
import { HashRouter } from 'react-router-dom'
import { BackButtonGuard } from './components/BackButtonGuard.tsx'
import { EyeAlertGate } from './components/EyeAlertGate.tsx'
import { TransitionGate } from './components/TransitionGate.tsx'
import { LinkSync } from './components/LinkSync.tsx'
import { eye, mockEye } from './eye/client.ts'
import { starsStore } from './lib/kingdoms.ts'
import { useLinkRole } from './services/link.ts'
import { useProfile, profileStore } from './lib/profile.ts'
import { AppRoutes } from './routes.tsx'
import { voiceSetting } from './lib/voice.ts'
import { ParentModeWatcher } from './components/ParentModeWatcher.tsx'

export default function App() {
  // a school term may have ended while the app was closed (next kingdom, lib/kingdoms.ts)
  useEffect(() => starsStore.check(), [])

  // A linked PARENT phone shows the parent pages only: no eye, no alerts, no transition assistant.
  const parentPhone = useLinkRole()?.role === 'parent'
  const { setupDone } = useProfile()
  useEffect(() => {
    if (parentPhone) return
    if (mockEye !== null) {
      // web: the mock emitter runs from the start so every screen has live data
      void eye.start()
      return () => {
        void eye.stop()
      }
    }
    // Android (Menna 2026-11-21): once the setup is done, the eye starts by itself when the app opens
    // (first time: /setup starts it, with the permission step). The service keeps running when the
    // app is in the background, so there is no stop() here.
    if (setupDone) void eye.start().catch((e: unknown) => console.warn('[eye] start', e))
    // the parent's spoken-alerts choice (lib/voice.ts) for the native overlays
    if (eye.setVoiceAlerts) void eye.setVoiceAlerts({ on: voiceSetting.get() }).catch(() => {})
    const gender = profileStore.get().gender // boy / girl for the native overlays' texts and clips
    if (gender && eye.setChildProfile) void eye.setChildProfile({ gender }).catch(() => {})
  }, [parentPhone, setupDone])

  // HashRouter: works from Capacitor and from any static host (Safari demo) without
  // server-side route fallbacks.
  return (
    <HashRouter>
      <BackButtonGuard />
      {!parentPhone && <EyeAlertGate />}
      {!parentPhone && <TransitionGate />}
      <LinkSync />
      <ParentModeWatcher />
      <AppRoutes />
    </HashRouter>
  )
}
