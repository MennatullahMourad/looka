// In-memory LinkBackend for tests: same behaviour as Firestore + firestore.rules for what the app
// does (one shared "server" object, one backend per phone). Not used by the app itself.
import type { ChildDoc, DailySummary, LinkBackend, RemoteSettings } from './linking.ts'

export type MemoryServer = {
  links: Map<string, { childUid: string; expiresAt: number }>
  children: Map<string, ChildDoc>
  parents: Map<string, Set<string>> // childUid -> parent uids
  watchers: Map<string, Set<(d: ChildDoc | null) => void>>
  now: () => number
}

export function memoryServer(now: () => number = Date.now): MemoryServer {
  return { links: new Map(), children: new Map(), parents: new Map(), watchers: new Map(), now }
}

let next = 0

export function memoryBackend(server: MemoryServer, uid = `uid-${++next}`): LinkBackend & { uid: string } {
  const canRead = (childUid: string) => uid === childUid || (server.parents.get(childUid)?.has(uid) ?? false)
  const notify = (childUid: string) => {
    const d = server.children.get(childUid) ?? null
    server.watchers.get(childUid)?.forEach((cb) => cb(d && structuredClone(d)))
  }
  return {
    uid,
    async signIn() {
      return uid
    },
    async createLink(code, childUid, expiresAt) {
      if (childUid !== uid) throw new Error('permission-denied')
      if (!/^\d{6}$/.test(code) || expiresAt > server.now() + 15 * 60_000 || expiresAt <= server.now()) throw new Error('permission-denied')
      if (server.links.has(code)) throw new Error('permission-denied') // no update of an existing code
      server.links.set(code, { childUid, expiresAt })
    },
    async claimLink(code, parentUid, now) {
      const l = server.links.get(code)
      if (!l || l.expiresAt <= now || l.expiresAt <= server.now()) return null
      if (parentUid !== uid) throw new Error('permission-denied')
      if (!server.parents.has(l.childUid)) server.parents.set(l.childUid, new Set())
      server.parents.get(l.childUid)!.add(parentUid)
      notify(l.childUid)
      return l.childUid
    },
    async writeChild(childUid, doc: ChildDoc) {
      if (childUid !== uid) throw new Error('permission-denied')
      server.children.set(childUid, structuredClone(doc))
      notify(childUid)
    },
    async writeSummary(childUid, today: DailySummary, updatedAt) {
      const d = server.children.get(childUid)
      if (childUid !== uid || !d) throw new Error(d ? 'permission-denied' : 'not-found')
      server.children.set(childUid, { ...d, today: structuredClone(today), updatedAt })
      notify(childUid)
    },
    async writeWeek(childUid, week: DailySummary[], updatedAt) {
      const d = server.children.get(childUid)
      if (childUid !== uid || !d) throw new Error(d ? 'permission-denied' : 'not-found')
      server.children.set(childUid, { ...d, week: structuredClone(week), updatedAt })
      notify(childUid)
    },
    async writeSettings(childUid, s: RemoteSettings, at) {
      const d = server.children.get(childUid)
      if (!d) throw new Error('not-found')
      if (!(server.parents.get(childUid)?.has(uid))) throw new Error('permission-denied')
      server.children.set(childUid, { ...d, schedule: { ...s.schedule }, studyOn: s.studyOn, sleepOn: s.sleepOn, settingsBy: 'parent', settingsAt: at })
      notify(childUid)
    },
    watchChild(childUid, onDoc) {
      const cb = (d: ChildDoc | null) => onDoc(canRead(childUid) ? d : null)
      if (!server.watchers.has(childUid)) server.watchers.set(childUid, new Set())
      server.watchers.get(childUid)!.add(cb)
      const d = server.children.get(childUid) ?? null
      queueMicrotask(() => cb(d && structuredClone(d)))
      return () => {
        server.watchers.get(childUid)?.delete(cb)
      }
    },
    async countParents(childUid) {
      if (childUid !== uid) throw new Error('permission-denied')
      return server.parents.get(childUid)?.size ?? 0
    },
    async unlinkAll(childUid) {
      if (childUid !== uid) throw new Error('permission-denied')
      server.parents.delete(childUid)
      notify(childUid)
    },
  }
}
