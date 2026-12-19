// What the screens call for parent linking, on top of a LinkBackend. Remembers this phone's role
// (child phone or parent phone) in localStorage. Pure TypeScript, tested with the memory backend.
import {
  CODE_RE,
  LINK_TTL_MS,
  cryptoRandom,
  makeCode,
  normalizeCode,
  sameSettings,
  shouldApplyRemote,
  type ChildDoc,
  type DailySummary,
  type LinkBackend,
  type LinkRole,
  type LinkedChild,
  type RemoteSettings,
} from './linking.ts'

type KV = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>
const ROLE_KEY = 'looka.link.v1'
const NET_TIMEOUT_MS = 15_000

/** Firestore waits a long time when offline; the screens should answer within seconds. */
function withTimeout<T>(p: Promise<T>, ms = NET_TIMEOUT_MS): Promise<T> {
  return new Promise((resolve, reject) => {
    const id = setTimeout(() => reject(new Error('timeout')), ms)
    p.then(
      (v) => (clearTimeout(id), resolve(v)),
      (e) => (clearTimeout(id), reject(e)),
    )
  })
}
const APPLIED_KEY = 'looka.link.appliedParentAt.v1'

export type ClaimResult = 'ok' | 'bad_code' | 'unknown_or_expired' | 'offline'

function readRole(storage: KV | null): LinkRole | null {
  try {
    const r = JSON.parse(storage?.getItem(ROLE_KEY) ?? 'null') as unknown
    if (typeof r === 'object' && r !== null) {
      const o = r as Record<string, unknown>
      if (o.role === 'child' && typeof o.childUid === 'string' && o.childUid) return { role: 'child', childUid: o.childUid }
      if (o.role === 'parent' && typeof o.childUid === 'string' && o.childUid) {
        const list = Array.isArray(o.children) ? o.children : []
        const children: LinkedChild[] = []
        for (const c of list) {
          const x = c as Record<string, unknown>
          if (x && typeof x.uid === 'string' && x.uid && !children.some((k) => k.uid === x.uid))
            children.push({ uid: x.uid, name: typeof x.name === 'string' ? x.name.slice(0, 30) : '' })
        }
        if (!children.some((k) => k.uid === o.childUid)) children.unshift({ uid: o.childUid, name: '' }) // older app: one child
        return { role: 'parent', childUid: o.childUid, children }
      }
    }
  } catch {
    // broken storage
  }
  return null
}

export function createLinkController(deps: {
  backend: () => Promise<LinkBackend> | null
  storage?: KV | null
  now?: () => number
  rand?: () => number
}) {
  const storage = deps.storage === undefined ? (typeof localStorage === 'undefined' ? null : localStorage) : deps.storage
  const now = deps.now ?? Date.now
  const rand = deps.rand ?? cryptoRandom
  let role = readRole(storage)
  const listeners = new Set<() => void>()

  function setRole(r: LinkRole | null) {
    role = r
    try {
      if (r) storage?.setItem(ROLE_KEY, JSON.stringify(r))
      else storage?.removeItem(ROLE_KEY)
    } catch {
      // storage blocked: this session only
    }
    listeners.forEach((l) => l())
  }

  async function need(): Promise<LinkBackend> {
    const b = deps.backend()
    if (!b) throw new Error('linking is off (no Firebase config in this build)')
    return b
  }

  return {
    /** false when the app was built without a Firebase config */
    available: () => deps.backend() !== null,
    role: () => role,
    subscribe(l: () => void) {
      listeners.add(l)
      return () => {
        listeners.delete(l)
      }
    },

    // ---- child phone ----
    /** Publish a new 6-digit code (valid LINK_TTL_MS). Tries another code if one is taken. */
    async createCode(): Promise<{ code: string; expiresAt: number }> {
      const b = await need()
      const uid = await withTimeout(b.signIn())
      let lastError: unknown = null
      for (let i = 0; i < 5; i++) {
        const code = makeCode(rand)
        const expiresAt = now() + LINK_TTL_MS
        try {
          await withTimeout(b.createLink(code, uid, expiresAt))
          if (role?.role !== 'child' || role.childUid !== uid) setRole({ role: 'child', childUid: uid })
          return { code, expiresAt }
        } catch (e) {
          lastError = e
        }
      }
      throw lastError ?? new Error('could not create a code')
    },
    async countParents(): Promise<number> {
      if (role?.role !== 'child') return 0
      return withTimeout((await need()).countParents(role.childUid))
    },
    async unlinkAll(): Promise<void> {
      if (role?.role !== 'child') return
      await withTimeout((await need()).unlinkAll(role.childUid))
    },

    // ---- parent phone ----
    /** Link one more child (or the first). `name`: the parent's name for this child, kept on this phone only. */
    async claim(input: string, name = ''): Promise<ClaimResult> {
      const code = normalizeCode(input)
      if (!CODE_RE.test(code)) return 'bad_code'
      let childUid: string | null
      try {
        const b = await need()
        childUid = await withTimeout(b.signIn().then((uid) => b.claimLink(code, uid, now())))
      } catch {
        return 'offline'
      }
      if (!childUid) return 'unknown_or_expired'
      const before = role?.role === 'parent' ? role.children.filter((c) => c.uid !== childUid) : []
      setRole({ role: 'parent', childUid, children: [...before, { uid: childUid, name: name.trim().slice(0, 30) }] })
      return 'ok'
    },
    /** parent: show another linked child */
    selectChild(uid: string) {
      if (role?.role === 'parent' && role.children.some((c) => c.uid === uid)) setRole({ ...role, childUid: uid })
    },
    /** parent: forget one child on this phone; the last one -> not linked any more */
    removeChild(uid: string) {
      if (role?.role !== 'parent') return
      const children = role.children.filter((c) => c.uid !== uid)
      if (children.length === 0) setRole(null)
      else setRole({ role: 'parent', childUid: role.childUid === uid ? children[0]!.uid : role.childUid, children })
    },
    watchChild(onDoc: (doc: ChildDoc | null) => void): () => void {
      if (role?.role !== 'parent') return () => {}
      const childUid = role.childUid
      let stop: (() => void) | null = null
      let stopped = false
      void need().then(async (b) => {
        await b.signIn()
        if (!stopped) stop = b.watchChild(childUid, onDoc)
      }).catch(() => onDoc(null))
      return () => {
        stopped = true
        stop?.()
      }
    },
    async setSettings(s: RemoteSettings): Promise<void> {
      if (role?.role !== 'parent') throw new Error('not a parent phone')
      await withTimeout((await need()).writeSettings(role.childUid, s, now()))
    },

    /** Forget the link on this phone (the parent phone "يلغي الربط"; the child phone after unlinkAll). */
    forget() {
      setRole(null)
    },

    // ---- for the child sync ----
    lastAppliedParentAt(): number | null {
      try {
        const v = Number(storage?.getItem(APPLIED_KEY))
        return Number.isFinite(v) && v > 0 ? v : null
      } catch {
        return null
      }
    },
    setLastAppliedParentAt(at: number) {
      try {
        storage?.setItem(APPLIED_KEY, String(at))
      } catch {
        // storage blocked
      }
    },
  }
}

export type LinkController = ReturnType<typeof createLinkController>

export type ChildSources = {
  getSettings(): RemoteSettings
  subscribeSettings(cb: () => void): () => void
  applySettings(s: RemoteSettings): void
  getSummary(): DailySummary
  subscribeSummary(cb: () => void): () => void
  /** the last 7 days, oldest first (optional) */
  getWeek?(): DailySummary[]
}

/**
 * Child phone, while it is linked: keeps children/{childUid} in step.
 *   local settings changed -> whole document (settingsBy child)
 *   summary changed        -> only `today`, at most every `summaryEveryMs`
 *   a parent changed the settings (remote) -> applied on this phone once
 */
export function startChildSync(
  backend: LinkBackend,
  childUid: string,
  ctl: Pick<LinkController, 'lastAppliedParentAt' | 'setLastAppliedParentAt'>,
  src: ChildSources,
  opts: { now?: () => number; summaryEveryMs?: number; weekEveryMs?: number; onError?: (e: unknown) => void } = {},
): () => void {
  const now = opts.now ?? Date.now
  const every = opts.summaryEveryMs ?? 60_000
  const weekEvery = opts.weekEveryMs ?? 10 * 60_000
  let lastWeekAt = -Infinity
  const onError = opts.onError ?? (() => {})
  let known: RemoteSettings | null = null // the settings the server has, as far as this phone knows
  let exists = false
  let lastSummaryAt = 0
  let timer: ReturnType<typeof setTimeout> | null = null
  let stopped = false

  const writeAll = () => {
    const s = src.getSettings()
    known = s
    exists = true
    const t = now()
    const doc: ChildDoc = { ...s, today: src.getSummary(), settingsBy: 'child', settingsAt: t, updatedAt: t }
    lastSummaryAt = t
    backend.writeChild(childUid, doc).then(() => {
      lastWeekAt = -Infinity // writeChild replaces the whole document: send the week again
      pushWeek()
    }, onError)
  }

  const stopWatch = backend.watchChild(childUid, (doc) => {
    if (stopped) return
    if (!doc) {
      if (!exists) writeAll() // first link: create the document
      return
    }
    exists = true
    if (shouldApplyRemote(doc, ctl.lastAppliedParentAt())) {
      const s: RemoteSettings = { schedule: { ...doc.schedule }, studyOn: doc.studyOn, sleepOn: doc.sleepOn }
      known = s
      ctl.setLastAppliedParentAt(doc.settingsAt)
      if (!sameSettings(s, src.getSettings())) src.applySettings(s)
    } else if (known === null) {
      known = { schedule: { ...doc.schedule }, studyOn: doc.studyOn, sleepOn: doc.sleepOn }
      if (!sameSettings(known, src.getSettings())) writeAll() // changed on this phone while offline
    }
  })

  const stopSettings = src.subscribeSettings(() => {
    if (stopped || known === null) return
    if (!sameSettings(known, src.getSettings())) writeAll()
  })

  const pushSummary = () => {
    timer = null
    if (stopped || !exists) return
    lastSummaryAt = now()
    backend.writeSummary(childUid, src.getSummary(), lastSummaryAt).catch(onError)
    pushWeek()
  }
  // the week goes in its own write: if the server rules are older than the app, only this write fails
  const pushWeek = () => {
    if (!backend.writeWeek || !src.getWeek || now() - lastWeekAt < weekEvery) return
    lastWeekAt = now()
    backend.writeWeek(childUid, src.getWeek().slice(-7), lastWeekAt).catch(onError)
  }
  const stopSummary = src.subscribeSummary(() => {
    if (stopped || !exists || timer) return
    const wait = Math.max(0, lastSummaryAt + every - now())
    timer = setTimeout(pushSummary, wait)
  })

  return () => {
    stopped = true
    if (timer) clearTimeout(timer)
    stopWatch()
    stopSettings()
    stopSummary()
  }
}
