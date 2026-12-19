// Tests of ../../../firestore.rules on the Firestore EMULATOR (needs Java; not part of `npm test`).
// Run on the laptop: `npm run test:rules` (in app/). The emulator is downloaded by firebase-tools the
// first time. Nothing here touches the real Firebase project.
import { readFileSync } from 'node:fs'
import { assertFails, assertSucceeds, initializeTestEnvironment, type RulesTestEnvironment } from '@firebase/rules-unit-testing'
import { deleteDoc, doc, getDoc, getDocs, collection, setDoc, updateDoc } from 'firebase/firestore'
import { afterAll, beforeAll, beforeEach, describe, it } from 'vitest'

let env: RulesTestEnvironment
const MIN = 60_000
const SETTINGS = { schedule: { studyAt: '19:30', sleepAt: '21:30' }, studyOn: true, sleepOn: true }
const TODAY = { date: '2026-11-21', screenMin: 1, eyeBreaks: { done: 0, planned: 0 }, tooCloseAlerts: 0, longestSessionMin: 1, visualLoad: 'low', storiesFinished: 0 }
const childDoc = (by = 'child') => ({ ...SETTINGS, today: TODAY, settingsBy: by, settingsAt: Date.now(), updatedAt: Date.now() })

beforeAll(async () => {
  env = await initializeTestEnvironment({
    projectId: 'demo-looka-rules',
    firestore: { rules: readFileSync(new URL('../../../firestore.rules', import.meta.url), 'utf8') },
  })
})
afterAll(async () => env?.cleanup())
beforeEach(async () => env.clearFirestore())

const as = (uid: string) => env.authenticatedContext(uid).firestore()
const anon = () => env.unauthenticatedContext().firestore()

async function linkedParent(code = '123456') {
  await assertSucceeds(setDoc(doc(as('kid'), 'links', code), { childUid: 'kid', expiresAt: Date.now() + 10 * MIN }))
  await assertSucceeds(setDoc(doc(as('kid'), 'children', 'kid'), childDoc()))
  await assertSucceeds(setDoc(doc(as('mom'), 'children', 'kid', 'parents', 'mom'), { code }))
}

describe('links', () => {
  it('the child creates its own short-lived code; nobody can take it over or list codes', async () => {
    await assertFails(setDoc(doc(anon(), 'links', '123456'), { childUid: 'kid', expiresAt: Date.now() + MIN }))
    await assertFails(setDoc(doc(as('kid'), 'links', '123456'), { childUid: 'other', expiresAt: Date.now() + MIN }))
    await assertFails(setDoc(doc(as('kid'), 'links', '123456'), { childUid: 'kid', expiresAt: Date.now() + 60 * MIN }))
    await assertFails(setDoc(doc(as('kid'), 'links', '12ab56'), { childUid: 'kid', expiresAt: Date.now() + MIN }))
    await assertSucceeds(setDoc(doc(as('kid'), 'links', '123456'), { childUid: 'kid', expiresAt: Date.now() + MIN }))
    await assertFails(setDoc(doc(as('eve'), 'links', '123456'), { childUid: 'eve', expiresAt: Date.now() + MIN }))
    await assertSucceeds(getDoc(doc(as('mom'), 'links', '123456')))
    await assertFails(getDocs(collection(as('mom'), 'links')))
  })
})

describe('children', () => {
  it('a parent joins only with a valid, unexpired code for THAT child', async () => {
    await assertSucceeds(setDoc(doc(as('kid'), 'links', '111111'), { childUid: 'kid', expiresAt: Date.now() + MIN }))
    await assertSucceeds(setDoc(doc(as('kid'), 'children', 'kid'), childDoc()))
    await assertFails(setDoc(doc(as('mom'), 'children', 'kid', 'parents', 'mom'), { code: '999999' }))
    await assertFails(setDoc(doc(as('mom'), 'children', 'kid', 'parents', 'dad'), { code: '111111' }))
    await assertFails(setDoc(doc(as('mom'), 'children', 'other', 'parents', 'mom'), { code: '111111' }))
    await assertFails(getDoc(doc(as('mom'), 'children', 'kid')))
    await assertSucceeds(setDoc(doc(as('mom'), 'children', 'kid', 'parents', 'mom'), { code: '111111' }))
    await assertSucceeds(getDoc(doc(as('mom'), 'children', 'kid')))
  })

  it('an expired code does not link', async () => {
    await env.withSecurityRulesDisabled(async (ctx) => {
      await setDoc(doc(ctx.firestore(), 'links', '222222'), { childUid: 'kid', expiresAt: Date.now() - 1 })
    })
    await assertFails(setDoc(doc(as('mom'), 'children', 'kid', 'parents', 'mom'), { code: '222222' }))
  })

  it('the child writes only the allowed shape (no name, no extra fields)', async () => {
    await assertFails(setDoc(doc(as('kid'), 'children', 'kid'), { ...childDoc(), childName: 'Ali' }))
    await assertFails(setDoc(doc(as('kid'), 'children', 'kid'), { ...childDoc(), schedule: { studyAt: '7pm', sleepAt: '21:30' } }))
    await assertFails(setDoc(doc(as('eve'), 'children', 'kid'), childDoc()))
    await assertSucceeds(setDoc(doc(as('kid'), 'children', 'kid'), childDoc()))
    await assertSucceeds(updateDoc(doc(as('kid'), 'children', 'kid'), { today: { ...TODAY, screenMin: 5 }, updatedAt: Date.now() }))
  })

  it('a linked parent may change only the settings, marked as parent', async () => {
    await linkedParent()
    const ref = doc(as('mom'), 'children', 'kid')
    await assertSucceeds(updateDoc(ref, { schedule: { studyAt: '18:00', sleepAt: '21:00' }, sleepOn: false, settingsBy: 'parent', settingsAt: Date.now() }))
    await assertFails(updateDoc(ref, { schedule: { studyAt: '18:30', sleepAt: '21:00' }, settingsBy: 'child', settingsAt: Date.now() }))
    await assertFails(updateDoc(ref, { today: TODAY }))
    await assertFails(deleteDoc(ref))
    await assertFails(updateDoc(doc(as('eve'), 'children', 'kid'), { studyOn: false, settingsBy: 'parent', settingsAt: Date.now() }))
  })

  it('the child sees and removes linked parents; then the parent cannot read', async () => {
    await linkedParent()
    await assertFails(getDocs(collection(as('mom'), 'children', 'kid', 'parents')))
    const all = await assertSucceeds(getDocs(collection(as('kid'), 'children', 'kid', 'parents')))
    for (const d of all.docs) await assertSucceeds(deleteDoc(doc(as('kid'), 'children', 'kid', 'parents', d.id)))
    await assertFails(getDoc(doc(as('mom'), 'children', 'kid')))
  })
})
