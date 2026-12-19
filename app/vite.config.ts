import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

// Art lives in the repo-level `assets/` folder (shared by both team members).
// Serving it as Vite's publicDir means: assets/looka/wave.png -> <base>looka/wave.png,
// with no copies in git. Use the `asset()` helper in src/lib/asset.ts to build URLs.
const assetsDir = fileURLToPath(new URL('../assets', import.meta.url))

export default defineConfig({
  // Relative base so the built app also works inside Capacitor and from any sub-path.
  base: './',
  publicDir: assetsDir,
  plugins: [react()],
  test: {
    environment: 'node',
    include: ['src/**/*.test.ts', 'src/**/*.test.tsx'],
  },
})
