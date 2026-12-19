// The app's single link controller (Firebase backend when app/.env has a config) + React hooks.
import { useSyncExternalStore } from 'react'
import { getFirebaseBackend } from './firebaseBackend.ts'
import { createLinkController } from './linkController.ts'
import type { LinkRole } from './linking.ts'

export const link = createLinkController({ backend: getFirebaseBackend })

export function useLinkRole(): LinkRole | null {
  return useSyncExternalStore(link.subscribe, link.role)
}
