// One place that decides which `LookaEye` implementation the UI talks to.
// - Web (dev server, a built site, Safari on iPhone): always the mock. There is no real eye
//   monitoring on the web yet, so the web is a demo / design preview with synthetic data.
//   (In-story monitoring on iPhone is lowest priority and will be a separate web
//   implementation later.)
// - Android: the real Kotlin plugin "LookaEye" when it is registered. While it is not built
//   yet, the mock is used ONLY in development builds (live reload), so the screens get data.
// - Android production build without the plugin: still `registerPlugin('LookaEye')`, so calls
//   fail with Capacitor's "not implemented" error instead of showing fake eye data on a phone.

import { Capacitor, registerPlugin } from '@capacitor/core'
import { createMockEye, type MockEye } from './mockEye.ts'
import type { LookaEyePlugin } from './types.ts'

const useMock =
  !Capacitor.isNativePlatform() || (import.meta.env.DEV && !Capacitor.isPluginAvailable('LookaEye'))

/** Non-null only when running on the mock (web, or Android dev builds without the plugin). */
export const mockEye: MockEye | null = useMock ? createMockEye() : null

export const eye: LookaEyePlugin = mockEye ?? registerPlugin<LookaEyePlugin>('LookaEye')
