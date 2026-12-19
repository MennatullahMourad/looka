// Only the Firestore rules tests (need the emulator): `npm run test:rules`.
import { defineConfig } from 'vitest/config'

export default defineConfig({
  test: {
    environment: 'node',
    include: ['src/**/*.rules-test.ts'],
    testTimeout: 20_000,
  },
})
