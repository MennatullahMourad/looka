// Mounted once in App.tsx. On the CHILD's phone: counts today's numbers from the eye plugin
// (lib/todayStats.ts) and, once a parent phone is linked, keeps Firebase in step
// (services/linkController.ts startChildSync). On a PARENT phone it does nothing.
import { useEffect, useRef } from 'react'
import { calibration, makeReceipt, receiptsStore } from '../eye/confidence.ts'
import { eye } from '../eye/client.ts'
import { watchNativeReceipts } from '../eye/nativeReceipts.ts'
import { useEyeEvents, useEyeState } from '../eye/useEye.ts'
import { profileStore } from '../lib/profile.ts'
import { todayStats } from '../lib/todayStats.ts'
import { transitionStore } from '../lib/transitionStore.ts'
import { getFirebaseBackend } from '../services/firebaseBackend.ts'
import { link, useLinkRole } from '../services/link.ts'
import { startChildSync, type ChildSources } from '../services/linkController.ts'

const sources: ChildSources = {
  getSettings: () => {
    const p = profileStore.get()
    const { schedule, demo } = transitionStore.get()
    return { schedule: demo ? demo.savedSchedule : schedule, studyOn: p.studyOn, sleepOn: p.sleepOn }
  },
  subscribeSettings: (cb) => {
    const a = profileStore.subscribe(cb)
    const b = transitionStore.subscribe(cb)
    return () => {
      a()
      b()
    }
  },
  applySettings: (s) => {
    transitionStore.setSchedule(s.schedule)
    profileStore.update({ studyOn: s.studyOn, sleepOn: s.sleepOn })
  },
  getSummary: todayStats.get,
  subscribeSummary: todayStats.subscribe,
  getWeek: () => [...todayStats.history().slice(-6), todayStats.get()],
}

function ChildStats() {
  const state = useEyeState()
  useEffect(() => {
    if (state) todayStats.onState(state)
  }, [state])
  const last = useRef(state)
  useEffect(() => {
    last.current = state
  }, [state])
  // receipts of alerts the native service raised while LOOKA was in the background (CONTRACT §5.15 proposed)
  useEffect(() => watchNativeReceipts(eye, receiptsStore), [])
  useEyeEvents((e) => {
    todayStats.onEvent(e)
    // alert receipt: the reason and the evidence for the parent (numbers only)
    const r = makeReceipt(e, last.current, calibration.get())
    if (r) receiptsStore.add(r)
  })
  return null
}

export function LinkSync() {
  const role = useLinkRole()
  const childUid = role?.role === 'child' ? role.childUid : null

  useEffect(() => {
    if (!childUid) return
    const pending = getFirebaseBackend()
    if (!pending) return
    let stop: (() => void) | null = null
    let cancelled = false
    void pending
      .then(async (b) => {
        const uid = await b.signIn()
        if (uid !== childUid) {
          // the anonymous sign-in of this phone was lost (app data cleared): the old link is dead
          link.forget()
          return
        }
        if (!cancelled) stop = startChildSync(b, childUid, link, sources, { onError: (e) => console.warn('[link] sync', e) })
      })
      .catch((e) => console.warn('[link] firebase', e))
    return () => {
      cancelled = true
      stop?.()
    }
  }, [childUid])

  return role?.role === 'parent' ? null : <ChildStats />
}
