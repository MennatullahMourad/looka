import { describe, expect, it, vi } from 'vitest'
import { asReceipt, makeReceipt, mergeReceipts, type Receipt } from './confidence.ts'
import { syncNativeReceipts, type ReceiptsApi } from './nativeReceipts.ts'

const native = (t: number, type = 'too_close') => ({
  id: `${type}@${t}`, t, type, confidence: 'not_sure', distanceCm: 22.4, calibrated: false, rate: 6, baseline: 15, staringSec: 12,
})

/** A fake native side: get never deletes, ack deletes only the given ids (AlertReceipts.kt). */
function fakeNative(items: ReturnType<typeof native>[]) {
  let pending = [...items]
  const api: ReceiptsApi = {
    getPendingReceipts: vi.fn(async () => ({ receipts: [...pending] })),
    ackReceipts: vi.fn(async ({ ids }: { ids: string[] }) => {
      pending = pending.filter((r) => !ids.includes(r.id))
    }),
  }
  return { api, pending: () => pending }
}

function fakeStore(canSave = true) {
  let saved: Receipt[] = []
  return { merge: (l: Receipt[]) => ((saved = mergeReceipts(saved, l)), canSave), all: () => saved }
}

describe('native receipts (CONTRACT §5.15 proposed)', () => {
  it('merge keeps each id once, old receipts get type@t, the oldest go over the cap', () => {
    const old = { t: 5, type: 'low_blink', confidence: 'confident', distanceCm: null, calibrated: true, rate: 6, baseline: 15, staringSec: 3 } as Receipt
    const m = mergeReceipts([old], [asReceipt(native(5, 'low_blink'))!, asReceipt(native(1))!, asReceipt(native(9))!], 2)
    expect(m.map((r) => r.id)).toEqual(['low_blink@5', 'too_close@9'])
  })

  it('a web receipt and the native one of the same alert are stored once', () => {
    const web = makeReceipt({ t: 7, type: 'too_close', value: 22.4 }, null, false)!
    expect(web.id).toBe('too_close@7')
    expect(mergeReceipts([web], [asReceipt(native(7))!])).toHaveLength(1)
  })

  it('rejects what is not a receipt', () => {
    expect(asReceipt({ ...native(1), type: 'back_ok' })).toBeNull()
    expect(asReceipt({ ...native(1), t: 'x' })).toBeNull()
    expect(asReceipt({ ...native(1), confidence: 'maybe' })).toBeNull()
    expect(asReceipt(null)).toBeNull()
  })

  it('saves, then acks only the saved ids', async () => {
    const n = fakeNative([native(1), native(2)])
    const s = fakeStore()
    expect(await syncNativeReceipts(n.api, s)).toBe(2)
    expect(s.all().map((r) => r.id)).toEqual(['too_close@1', 'too_close@2'])
    expect(n.api.ackReceipts).toHaveBeenCalledWith({ ids: ['too_close@1', 'too_close@2'] })
    expect(n.pending()).toEqual([])
  })

  it('without an ack (app killed, or storage blocked) they survive and are not duplicated on the next get', async () => {
    const n = fakeNative([native(1), native(2)])
    const s = fakeStore(false) // not saved -> no ack
    await syncNativeReceipts(n.api, s)
    expect(n.api.ackReceipts).not.toHaveBeenCalled()
    expect(n.pending()).toHaveLength(2)
    const s2 = fakeStore()
    await syncNativeReceipts(n.api, s2) // next start
    await syncNativeReceipts(n.api, s2) // and a resume: nothing left, nothing doubled
    expect(s2.all().map((r) => r.id)).toEqual(['too_close@1', 'too_close@2'])
    expect(n.pending()).toEqual([])
  })

  it('acks rejected entries too (they can never become valid) and logs only their count', async () => {
    const bad = { ...native(2), type: 'back_ok', id: 'back_ok@2' }
    const n = fakeNative([native(1), bad as ReturnType<typeof native>])
    const s = fakeStore()
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {})
    expect(await syncNativeReceipts(n.api, s)).toBe(1)
    expect(s.all().map((r) => r.id)).toEqual(['too_close@1'])
    expect(n.api.ackReceipts).toHaveBeenCalledWith({ ids: ['too_close@1', 'back_ok@2'] })
    expect(n.pending()).toEqual([])
    expect(warn).toHaveBeenCalledWith('[receipts] rejected 1 native entries')
    warn.mockRestore()
  })

  it('does nothing with an older plugin', async () => {
    expect(await syncNativeReceipts({}, fakeStore())).toBe(0)
  })
})
