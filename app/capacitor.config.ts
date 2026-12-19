import type { CapacitorConfig } from '@capacitor/cli'

// The Android project is generated on a laptop with Android Studio:
//   cd app && npm run build && npx cap add android && npx cap sync android
// appId is a choice made when scaffolding (the camera spike uses com.looka.spike).
const config: CapacitorConfig = {
  appId: 'com.looka.app',
  appName: 'LOOKA',
  webDir: 'dist',
  // the WebView's colour before the page paints (tokens.css --sky): no white flash after the splash
  backgroundColor: '#bde6ff',
  plugins: {
    // the system splash stays until src/main.tsx hides it (first screen painted), then fades out
    SplashScreen: {
      launchAutoHide: false,
      backgroundColor: '#bde6ff',
      showSpinner: false,
    },
  },
}

export default config
