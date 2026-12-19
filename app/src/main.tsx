import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

// Fonts are bundled (npm @fontsource), so the app works offline: no CDN.
import '@fontsource/baloo-bhaijaan-2/arabic-400.css'
import '@fontsource/baloo-bhaijaan-2/arabic-600.css'
import '@fontsource/baloo-bhaijaan-2/arabic-700.css'
import '@fontsource/baloo-bhaijaan-2/arabic-800.css'
import '@fontsource/baloo-bhaijaan-2/latin-400.css'
import '@fontsource/baloo-bhaijaan-2/latin-600.css'
import '@fontsource/baloo-bhaijaan-2/latin-700.css'
import '@fontsource/baloo-bhaijaan-2/latin-800.css'
import '@fontsource/fredoka/latin-600.css'
import '@fontsource/fredoka/latin-700.css'

import './styles/tokens.css'
import './styles/global.css'
import './styles/night.css'
import './lib/theme.ts' // applies the saved day / night theme before the first paint
import App from './App.tsx'

const root = document.getElementById('root')
if (!root) throw new Error('#root not found in index.html')

createRoot(root).render(
  <StrictMode>
    <App />
  </StrictMode>,
)

// Opening (Menna 2026-11-28: "splash, then a white screen, then Looka, with no transition"): the system
// splash stays (capacitor.config.ts launchAutoHide: false) until the first screen has painted with its
// fonts and pictures, then fades out, so the app appears in one smooth step. Never waits more than 2.5 s.
void (async () => {
  const painted = new Promise<void>((done) => requestAnimationFrame(() => requestAnimationFrame(() => done())))
  const images = () =>
    Promise.all(
      [...document.images].filter((img) => !img.complete).map((img) => new Promise<void>((done) => {
        img.addEventListener('load', () => done(), { once: true })
        img.addEventListener('error', () => done(), { once: true })
      })),
    )
  const ready = painted.then(() => document.fonts?.ready).then(images)
  await Promise.race([ready, new Promise((done) => setTimeout(done, 2500))])
  try {
    const { SplashScreen } = await import('@capacitor/splash-screen')
    await SplashScreen.hide({ fadeOutDuration: 350 })
  } catch {
    // web preview without the plugin: nothing to hide
  }
})()
