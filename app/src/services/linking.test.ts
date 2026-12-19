import { describe, expect, it, vi } from 'vitest'
import { firebaseConfig } from './firebaseBackend.ts'
import { createLinkController, startChildSync, type ChildSources } from './linkController.ts'
import { LINK_TTL_MS, makeCode, normalizeCode, sanitizeChildDoc, shouldApplyRemote, type ChildDoc, type RemoteSettings } from './linking.ts'
import { memoryBackend, memoryServer } from './memoryBackend.ts'
import type { DailySummary } from '../eye/types.ts'

function mem() {
  const m = new Map<string, string>()
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), removeItem: (k: string) => void m.delete(k) }
}

const SUMMARY: DailySummary = {
  date: '2026-11-21', screenMin: 12, eyeBreaks: { done: 1, planned: 2 }, tooCloseAlerts: 3, longestSessionMin: 9, visualLoad: 'medium', storiesFinished: 0,
}

describe('codes', () => {
  it('makes 6 digits, also at the edges of rand', () => {
    expect(makeCode(() => 0)).toBe('000000')
    expect(makeCode(() => 0.999999)).toBe('999999')
    expect(makeCode(() => 0.5)).toMatch(/^\d{6}$/)
  })
  it('accepts Arabic-Indic digits and spaces', () => {
    expect(normalizeCode('١٢٣ ٤٥٦')).toBe('123456')
  })
})

describe('firebaseConfig', () => {
  it('is null without the required values', () => {
    expect(firebaseConfig({})).toBeNull()
    expect(firebaseConfig({ VITE_FIREBASE_API_KEY: 'k', VITE_FIREBASE_PROJECT_ID: 'p' })).toBeNull()
  })
  it('reads the VITE_FIREBASE_ names', () => {
    const c = firebaseConfig({
      VITE_FIREBASE_API_KEY: 'k', VITE_FIREBASE_AUTH_DOMAIN: 'p.firebaseapp.com', VITE_FIREBASE_PROJECT_ID: 'p', VITE_FIREBASE_APP_ID: '1:2:web:3',
    })
    expect(c?.projectId).toBe('p')
  })
})

describe('sanitizeChildDoc / shouldApplyRemote', () => {
  it('drops broken documents and unknown fields', () => {
    expect(sanitizeChildDoc(null)).toBeNull()
    expect(sanitizeChildDoc({ schedule: { studyAt: '25:00', sleepAt: '21:00' } })).toBeNull()
    const d = sanitizeChildDoc({ schedule: { studyAt: '19:30', sleepAt: '21:30' }, childName: 'x', today: { date: 'bad' }, settingsBy: 'parent', settingsAt: 5 })
    expect(d).not.toHaveProperty('childName')
    expect(d?.today).toBeNull()
    expect(d?.studyOn).toBe(true)
  })
  it('applies a parent change once, whatever the clocks', () => {
    const doc = { settingsBy: 'parent', settingsAt: 100 } as ChildDoc
    expect(shouldApplyRemote(doc, null)).toBe(true)
    expect(shouldApplyRemote(doc, 100)).toBe(false)
    expect(shouldApplyRemote({ ...doc, settingsAt: 50 }, 100)).toBe(true) // parent clock behind: still a new change
    expect(shouldApplyRemote({ ...doc, settingsBy: 'child' }, null)).toBe(false)
  })
})

/** Two phones on one fake server. */
function setup() {
  let t = Date.parse('2026-11-21T10:00:00')
  const now = () => t
  const server = memoryServer(now)
  const childB = memoryBackend(server, 'child-1')
  const parentB = memoryBackend(server, 'parent-1')
  let r = 0.123456
  const child = createLinkController({ backend: () => Promise.resolve(childB), storage: mem(), now, rand: () => (r = (r * 7.31) % 1) })
  const parent = createLinkController({ backend: () => Promise.resolve(parentB), storage: mem(), now })
  return { server, child, parent, childB, parentB, advance: (ms: number) => (t += ms), now }
}

describe('link controller', () => {
  it('links a parent phone with the code, then forgets on request', async () => {
    const { child, parent, advance } = setup()
    const { code, expiresAt } = await child.createCode()
    expect(code).toMatch(/^\d{6}$/)
    expect(expiresAt - Date.parse('2026-11-21T10:00:00')).toBe(LINK_TTL_MS)
    expect(child.role()).toEqual({ role: 'child', childUid: 'child-1' })
    expect(await parent.claim('12')).toBe('bad_code')
    advance(60_000)
    expect(await parent.claim(code)).toBe('ok')
    expect(parent.role()).toEqual({ role: 'parent', childUid: 'child-1', children: [{ uid: 'child-1', name: '' }] })
    expect(await child.countParents()).toBe(1)
    parent.forget()
    expect(parent.role()).toBeNull()
  })

  it('refuses an expired or unknown code', async () => {
    const { child, parent, advance } = setup()
    const { code } = await child.createCode()
    advance(LINK_TTL_MS + 1)
    expect(await parent.claim(code)).toBe('unknown_or_expired')
    expect(await parent.claim(code === '000000' ? '111111' : '000000')).toBe('unknown_or_expired')
    expect(parent.role()).toBeNull()
  })

  it('picks another code when one is taken', async () => {
    const { server, child, now } = setup()
    const taken = makeCode(() => 0)
    server.links.set(taken, { childUid: 'someone', expiresAt: Number.MAX_SAFE_INTEGER })
    let calls = 0
    const c2 = createLinkController({
      backend: () => Promise.resolve(memoryBackend(server, 'child-2')),
      storage: mem(),
      now,
      rand: () => (calls++ < 6 ? 0 : 0.5), // first code = 000000 (taken), second = 555555
    })
    expect((await c2.createCode()).code).toBe('555555')
    expect(child.role()).toBeNull()
  })

  it('says offline when the network does not answer', async () => {
    vi.useFakeTimers()
    try {
      const hang = { signIn: () => new Promise<string>(() => {}) } as unknown as import('./linking.ts').LinkBackend
      const c = createLinkController({ backend: () => Promise.resolve(hang), storage: mem() })
      const r = c.claim('123456')
      await vi.advanceTimersByTimeAsync(15_000)
      expect(await r).toBe('offline')
    } finally {
      vi.useRealTimers()
    }
  })

  it('says offline when there is no backend', async () => {
    const c = createLinkController({ backend: () => null, storage: mem() })
    expect(c.available()).toBe(false)
    expect(await c.claim('123456')).toBe('offline')
  })
})

describe('child sync', () => {
  function childPhone(initial: RemoteSettings, summary: DailySummary = SUMMARY) {
    let settings = initial
    let today = summary
    const sListeners = new Set<() => void>()
    const tListeners = new Set<() => void>()
    const applied: RemoteSettings[] = []
    const src: ChildSources = {
      getSettings: () => settings,
      subscribeSettings: (cb) => (sListeners.add(cb), () => void sListeners.delete(cb)),
      applySettings: (s) => {
        applied.push(s)
        settings = s
        sListeners.forEach((l) => l())
      },
      getSummary: () => today,
      subscribeSummary: (cb) => (tListeners.add(cb), () => void tListeners.delete(cb)),
    }
    return {
      src,
      applied,
      setLocal(s: RemoteSettings) {
        settings = s
        sListeners.forEach((l) => l())
      },
      setToday(t: DailySummary) {
        today = t
        tListeners.forEach((l) => l())
      },
    }
  }
  const S0: RemoteSettings = { schedule: { studyAt: '19:30', sleepAt: '21:30' }, studyOn: true, sleepOn: true }
  const flush = () => new Promise((r) => setTimeout(r, 0))

  it('sends the last 7 days in their own write (weekly report on the parent phone), never more than 7', async () => {
    const { server, child, parent, childB } = setup()
    const { code } = await child.createCode()
    await parent.claim(code)
    const phone = childPhone(S0)
    const days = Array.from({ length: 9 }, (_, i) => ({ ...SUMMARY, date: `2026-11-${String(20 + i).padStart(2, '0')}` }))
    const src = { ...phone.src, getWeek: () => days }
    const stop = startChildSync(childB, 'child-1', child, src, { summaryEveryMs: 0 })
    await flush()
    await flush()
    const doc = server.children.get('child-1')!
    expect(doc.week?.map((d) => d.date)).toEqual(days.slice(-7).map((d) => d.date))
    stop()
  })

  it('creates the document, takes a parent change once, and never sends a name', async () => {
    const { server, child, parent, childB } = setup()
    const { code } = await child.createCode()
    await parent.claim(code)
    const phone = childPhone(S0)
    const stop = startChildSync(childB, 'child-1', child, phone.src, { summaryEveryMs: 0 })
    await flush()
    const doc = server.children.get('child-1')!
    expect(doc.schedule).toEqual(S0.schedule)
    expect(doc.today).toEqual(SUMMARY)
    expect(Object.keys(doc).sort()).toEqual(['schedule', 'settingsAt', 'settingsBy', 'sleepOn', 'studyOn', 'today', 'updatedAt'])

    await parent.setSettings({ ...S0, schedule: { studyAt: '18:00', sleepAt: '21:00' }, sleepOn: false })
    await flush()
    expect(phone.applied).toHaveLength(1)
    expect(phone.applied[0]).toEqual({ schedule: { studyAt: '18:00', sleepAt: '21:00' }, studyOn: true, sleepOn: false })
    // applying it did not write it back as a child change
    expect(server.children.get('child-1')!.settingsBy).toBe('parent')
    stop()
  })

  it('a change on the child phone overwrites the settings; the summary write keeps a parent change', async () => {
    vi.useFakeTimers()
    try {
      const { server, child, parent, childB } = setup()
      const { code } = await child.createCode()
      await parent.claim(code)
      const phone = childPhone(S0)
      const stop = startChildSync(childB, 'child-1', child, phone.src, { summaryEveryMs: 60_000 })
      await vi.advanceTimersByTimeAsync(0)
      phone.setLocal({ ...S0, studyOn: false })
      await vi.advanceTimersByTimeAsync(0)
      expect(server.children.get('child-1')!.studyOn).toBe(false)
      expect(server.children.get('child-1')!.settingsBy).toBe('child')

      // summary changes are throttled and touch only `today`
      phone.setToday({ ...SUMMARY, screenMin: 20 })
      phone.setToday({ ...SUMMARY, screenMin: 21 })
      await parent.setSettings({ ...S0, schedule: { studyAt: '17:00', sleepAt: '22:00' } })
      await vi.advanceTimersByTimeAsync(60_000)
      const d = server.children.get('child-1')!
      expect(d.today?.screenMin).toBe(21)
      expect(d.schedule.studyAt).toBe('17:00')
      stop()
    } finally {
      vi.useRealTimers()
    }
  })

  it('the parent cannot read after the child unlinks', async () => {
    const { child, parent, childB } = setup()
    const { code } = await child.createCode()
    await parent.claim(code)
    const stop = startChildSync(childB, 'child-1', child, childPhone(S0).src)
    await flush()
    const seen: (ChildDoc | null)[] = []
    const unwatch = parent.watchChild((d) => seen.push(d))
    await flush()
    await flush()
    expect(seen.at(-1)?.schedule).toEqual(S0.schedule)
    await child.unlinkAll()
    expect(seen.at(-1)).toBeNull()
    await expect(parent.setSettings(S0)).rejects.toThrow('permission-denied')
    unwatch()
    stop()
  })
})

describe('parent phone with several children (Menna 2026-11-28)', () => {
  it('keeps each linked child, switches and removes them; reads the old one-child role', async () => {
    const mem = new Map<string, string>()
    const storage = { getItem: (k: string) => mem.get(k) ?? null, setItem: (k: string, v: string) => void mem.set(k, v), removeItem: (k: string) => void mem.delete(k) }
    mem.set('looka.link.v1', JSON.stringify({ role: 'parent', childUid: 'old' }))
    const ctl = createLinkController({ backend: () => null, storage })
    expect(ctl.role()).toEqual({ role: 'parent', childUid: 'old', children: [{ uid: 'old', name: '' }] })
    ctl.removeChild('old')
    expect(ctl.role()).toBeNull()
  })

  it('a second child does not replace the first', async () => {
    const { server, child, parent, now } = setup()
    const child2 = createLinkController({ backend: () => Promise.resolve(memoryBackend(server, 'child-2')), storage: mem(), now, rand: () => 0.777 })
    expect(await parent.claim((await child.createCode()).code, 'سلمى')).toBe('ok')
    expect(await parent.claim((await child2.createCode()).code, 'يوسف')).toBe('ok')
    expect(parent.role()).toEqual({ role: 'parent', childUid: 'child-2', children: [{ uid: 'child-1', name: 'سلمى' }, { uid: 'child-2', name: 'يوسف' }] })
    parent.selectChild('child-1')
    expect(parent.role()?.childUid).toBe('child-1')
    parent.removeChild('child-1')
    expect(parent.role()).toEqual({ role: 'parent', childUid: 'child-2', children: [{ uid: 'child-2', name: 'يوسف' }] })
  })
})
