// Parent-chosen apps where LOOKA stays quiet (architecture v2, 2026-11-28). Plugin part: CONTRACT §5.14 draft.
export type InstalledApp = { label: string; package: string }

export type ExceptionsApi = {
  setExceptions?(o: { packages: string[] }): Promise<void>
  getInstalledApps?(): Promise<InstalledApp[] | { apps: InstalledApp[] }>
}

export const EXCEPTIONS_KEY = 'looka.exceptions.v1'

/** Test list for the browser (the mock has no real apps). */
export const DEMO_APPS: InstalledApp[] = [
  { label: 'Google Classroom', package: 'com.google.android.apps.classroom' },
  { label: 'Zoom', package: 'us.zoom.videomeetings' },
  { label: 'YouTube', package: 'com.google.android.youtube' },
  { label: 'YouTube Kids', package: 'com.google.android.apps.youtube.kids' },
  { label: 'Roblox', package: 'com.roblox.client' },
  { label: 'WhatsApp', package: 'com.whatsapp' },
]

export function readExceptions(): string[] {
  try {
    const v = JSON.parse(localStorage.getItem(EXCEPTIONS_KEY) ?? '[]') as unknown
    return Array.isArray(v) ? v.filter((x): x is string => typeof x === 'string') : []
  } catch {
    return []
  }
}

export function normalizeApps(r: InstalledApp[] | { apps: InstalledApp[] } | null | undefined): InstalledApp[] {
  const list = Array.isArray(r) ? r : (r?.apps ?? [])
  return list
    .filter((a) => a && typeof a.package === 'string' && typeof a.label === 'string')
    .sort((a, b) => a.label.localeCompare(b.label))
}

