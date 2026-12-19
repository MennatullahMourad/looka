// CONTRACT §5.15 (proposed, needs Shaimaa's OK): receipts of alerts the native service raised while LOOKA was in
// the background. Get (nothing is deleted) -> save in localStorage -> ack only the saved ids. If the app is killed
// between get and save, the next get returns them again; the merge keeps each id once.
import { asReceipt, receiptId, type Receipt } from './confidence.ts'

export type ReceiptsApi = {
  getPendingReceipts?(): Promise<{ receipts: unknown[] }>
  ackReceipts?(o: { ids: string[] }): Promise<void>
}

/** Returns how many receipts came from the native side (0 if the plugin has no such method). */
export async function syncNativeReceipts(api: ReceiptsApi, store: { merge(list: Receipt[]): boolean }): Promise<number> {
  if (typeof api.getPendingReceipts !== 'function') return 0
  const res = await api.getPendingReceipts()
  const raw = Array.isArray(res?.receipts) ? res.receipts : []
  const list: Receipt[] = []
  const rejectedIds: string[] = [] // can never become valid: acked too, so the native side drops them
  for (const x of raw) {
    const r = asReceipt(x)
    if (r) list.push(r)
    else {
      const id = (x as { id?: unknown } | null)?.id
      if (typeof id === 'string') rejectedIds.push(id)
    }
  }
  if (raw.length > list.length) console.warn(`[receipts] rejected ${raw.length - list.length} native entries`) // count only
  if (list.length > 0 && !store.merge(list)) {
    // not saved: keep the valid ones on the native side for the next try; the rejected ones can still go
    if (rejectedIds.length > 0) await api.ackReceipts?.({ ids: rejectedIds })
    return list.length
  }
  const ids = [...list.map(receiptId), ...rejectedIds]
  if (ids.length > 0) await api.ackReceipts?.({ ids })
  return list.length
}

/** At app start and each time LOOKA comes back to the front. Returns a stop function. */
export function watchNativeReceipts(api: ReceiptsApi, store: { merge(list: Receipt[]): boolean }): () => void {
  if (typeof api.getPendingReceipts !== 'function' || typeof document === 'undefined') return () => {}
  const run = () => void syncNativeReceipts(api, store).catch((e) => console.warn('[receipts] native sync', e))
  const onVisible = () => {
    if (document.visibilityState === 'visible') run()
  }
  run()
  document.addEventListener('visibilitychange', onVisible)
  return () => document.removeEventListener('visibilitychange', onVisible)
}
