// Where the child was in a story, kept IN MEMORY only (never saved to disk, never sent anywhere).
// An in-app alert is its own screen, so the Reader is closed and opened again after it: this lets
// the story come back to the same page, and the narration to the same second when the child taps play.
// Cleared when the child leaves the story on purpose or reaches the last page.
type Entry = { page: number; audioSec: number }

const saved = new Map<string, Entry>()

export const readerProgress = {
  /** the page to open on (0 when nothing is saved); never past the last page */
  page(storyId: string, pageCount: number): number {
    const e = saved.get(storyId)
    return e ? Math.max(0, Math.min(e.page, pageCount - 1)) : 0
  },
  setPage(storyId: string, page: number) {
    const e = saved.get(storyId)
    if (e && e.page === page) return // same page (e.g. the Reader opened again): keep its audio second
    saved.set(storyId, { page, audioSec: 0 })
  },
  /** keeps the second only if the story is still saved and it is for that page */
  setAudio(storyId: string, page: number, sec: number) {
    const e = saved.get(storyId)
    if (e && e.page === page && sec > 0) e.audioSec = sec
  },
  /** the second to start page `page` from, once (0 if none) */
  takeAudio(storyId: string, page: number): number {
    const e = saved.get(storyId)
    if (!e || e.page !== page) return 0
    const s = e.audioSec
    e.audioSec = 0
    return s
  },
  clear(storyId: string) {
    saved.delete(storyId)
  },
}
