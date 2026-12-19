// LinkBackend on Firebase (free Spark plan): anonymous auth + Firestore. Loaded lazily (dynamic
// import) so the app, its tests and a build without a Firebase config never load the SDK.
// Config: app/.env (gitignored), names in the repo's .env.example. No config -> linking is off.
import type { FirebaseOptions } from 'firebase/app'
import { sanitizeChildDoc, type ChildDoc, type LinkBackend, type RemoteSettings } from './linking.ts'

export function firebaseConfig(env: Record<string, string | undefined> = import.meta.env): FirebaseOptions | null {
  const c = {
    apiKey: env.VITE_FIREBASE_API_KEY,
    authDomain: env.VITE_FIREBASE_AUTH_DOMAIN,
    projectId: env.VITE_FIREBASE_PROJECT_ID,
    storageBucket: env.VITE_FIREBASE_STORAGE_BUCKET,
    messagingSenderId: env.VITE_FIREBASE_MESSAGING_SENDER_ID,
    appId: env.VITE_FIREBASE_APP_ID,
  }
  return c.apiKey && c.projectId && c.appId && c.authDomain ? c : null
}

let backend: Promise<LinkBackend> | null = null

/** The Firebase backend, or null when the app was built without a Firebase config. */
export function getFirebaseBackend(): Promise<LinkBackend> | null {
  const config = firebaseConfig()
  if (!config) return null
  backend ??= createFirebaseBackend(config)
  return backend
}

async function createFirebaseBackend(config: FirebaseOptions): Promise<LinkBackend> {
  const { initializeApp } = await import('firebase/app')
  const { initializeAuth, indexedDBLocalPersistence, browserLocalPersistence, signInAnonymously } = await import('firebase/auth')
  const fs = await import('firebase/firestore')

  const app = initializeApp(config)
  // indexedDB persistence works in the Capacitor web view and in Safari; no popup/redirect resolver needed
  const auth = initializeAuth(app, { persistence: [indexedDBLocalPersistence, browserLocalPersistence] })
  const db = fs.getFirestore(app)

  return {
    async signIn() {
      await auth.authStateReady()
      if (auth.currentUser) return auth.currentUser.uid
      return (await signInAnonymously(auth)).user.uid
    },
    async createLink(code, childUid, expiresAt) {
      // rules: create only (an existing code makes this fail), expiresAt <= now + 15 min
      await fs.setDoc(fs.doc(db, 'links', code), { childUid, expiresAt })
    },
    async claimLink(code, parentUid, now) {
      let snap
      try {
        snap = await fs.getDoc(fs.doc(db, 'links', code))
      } catch {
        return null
      }
      const d = snap.data()
      if (!snap.exists() || !d || typeof d.childUid !== 'string' || typeof d.expiresAt !== 'number' || d.expiresAt <= now) return null
      await fs.setDoc(fs.doc(db, 'children', d.childUid, 'parents', parentUid), { code })
      return d.childUid
    },
    async writeChild(childUid, doc: ChildDoc) {
      await fs.setDoc(fs.doc(db, 'children', childUid), doc)
    },
    async writeSummary(childUid, today, updatedAt) {
      await fs.updateDoc(fs.doc(db, 'children', childUid), { today, updatedAt })
    },
    async writeWeek(childUid, week, updatedAt) {
      await fs.updateDoc(fs.doc(db, 'children', childUid), { week, updatedAt })
    },
    async writeSettings(childUid, s: RemoteSettings, at) {
      await fs.updateDoc(fs.doc(db, 'children', childUid), {
        schedule: s.schedule, studyOn: s.studyOn, sleepOn: s.sleepOn, settingsBy: 'parent', settingsAt: at,
      })
    },
    watchChild(childUid, onDoc) {
      return fs.onSnapshot(
        fs.doc(db, 'children', childUid),
        (snap) => onDoc(snap.exists() ? sanitizeChildDoc(snap.data()) : null),
        () => onDoc(null),
      )
    },
    async countParents(childUid) {
      return (await fs.getDocs(fs.collection(db, 'children', childUid, 'parents'))).size
    },
    async unlinkAll(childUid) {
      const all = await fs.getDocs(fs.collection(db, 'children', childUid, 'parents'))
      await Promise.all(all.docs.map((d) => fs.deleteDoc(d.ref)))
    },
  }
}
