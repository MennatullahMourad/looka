import { describe, expect, it } from 'vitest'
import { forChild, isPackageId, loadStory, PACKAGE_IDS, pageText, parseStory } from './storyPackage.ts'

// File lists from Vite's glob (no node:fs, so the app tsconfig stays browser-only).
const ROOT = '../../../assets/'
const STORY_JSON = import.meta.glob('../../../assets/stories/*/story.json', { eager: true, import: 'default' })
const STORY_FILES = new Set(Object.keys(import.meta.glob('../../../assets/stories/**/*')))
const POSES = new Set(Object.keys(import.meta.glob('../../../assets/looka/*.png')))
const has = (rel: string) => STORY_FILES.has(`${ROOT}stories/${rel}`)
const storyJson = (id: string) => STORY_JSON[`${ROOT}stories/${id}/story.json`]

function minimal(): Record<string, unknown> {
  return {
    id: 'test-story',
    title: 'حكاية',
    ageMin: 6,
    ageMax: 12,
    category: 'تجربة',
    minutes: 3,
    reviewed: false,
    source: { kind: 'original', license: 'x', attribution: 'y', credits: [{ role: 'تأليف', name: 'فريق LOOKA' }] },
    pages: [{ lines: [{ who: 'narrator', text: 'كان يا ما كان' }] }],
  }
}

describe('parseStory', () => {
  it('accepts a minimal story', () => {
    const s = parseStory(minimal())
    expect(s.pages).toHaveLength(1)
    expect(pageText(s.pages[0]!)).toEqual(['كان يا ما كان'])
  })

  it('rejects a folder / id mismatch and a bad id', () => {
    expect(() => parseStory(minimal(), 'other')).toThrow(/folder/)
    expect(() => parseStory({ ...minimal(), id: 'Bad Id' })).toThrow(/id/)
  })

  it('rejects unsafe file paths', () => {
    for (const image of ['/etc/x.jpg', '../x.jpg', 'https://evil/x.jpg', 'a\\b.jpg']) {
      const s = minimal()
      s.pages = [{ lines: [{ who: 'narrator', text: 'x' }], image }]
      expect(() => parseStory(s)).toThrow(/file path/)
    }
  })

  it('checks questions and breaks', () => {
    const q = { prompt: 'س', options: [{ label: 'أ' }, { label: 'ب' }], correct: 1, right: 'صح', wrong: 'غلط' }
    const s = minimal()
    s.pages = [{ lines: [{ who: 'looka', text: 'x' }], question: q }]
    expect(parseStory(s).pages[0]!.question!.correct).toBe(1)
    s.pages = [{ lines: [{ who: 'looka', text: 'x' }], question: { ...q, correct: 2 } }]
    expect(() => parseStory(s)).toThrow(/correct/)
    s.pages = [{ lines: [{ who: 'looka', text: 'x' }], question: q, eyeBreak: { kind: 'look_far', seconds: 20, text: 'بص' } }]
    expect(() => parseStory(s)).toThrow(/OR/)
    s.pages = [{ lines: [{ who: 'looka', text: 'x' }], eyeBreak: { kind: 'sleep', seconds: 20, text: 'بص' } }]
    expect(() => parseStory(s)).toThrow(/kind/)
  })

  it('needs a source url for a library story, and a known speaker', () => {
    expect(() => parseStory({ ...minimal(), source: { kind: 'storyweaver', license: 'CC BY 4.0', attribution: 'a', credits: [{ role: 'تأليف', name: 'x' }] } })).toThrow(/url/)
    // a library story must name its author; every story needs credits
    expect(() => parseStory({ ...minimal(), source: { kind: 'storyweaver', url: 'https://x', license: 'CC BY 4.0', attribution: 'a', credits: [{ role: 'رسوم', name: 'x' }] } })).toThrow(/author/)
    expect(() => parseStory({ ...minimal(), source: { kind: 'original', license: 'x', attribution: 'y', credits: [] } })).toThrow(/credits/)
    const s = minimal()
    s.pages = [{ lines: [{ who: 'cat', text: 'x' }] }]
    expect(() => parseStory(s)).toThrow(/speaker/)
  })
})

describe('shipped packages', () => {
  it('PACKAGE_IDS match the folders that have a story.json', () => {
    const folders = Object.keys(STORY_JSON)
      .map((k) => k.split('/').at(-2)!)
      .sort()
    expect([...PACKAGE_IDS].sort()).toEqual(folders)
  })

  it.each([...PACKAGE_IDS])('%s: story.json is valid, every file it names exists, it has credits', (id) => {
    const s = parseStory(storyJson(id), id)
    for (const p of s.pages) {
      if (p.image) expect(has(`${id}/${p.image}`), p.image).toBe(true)
      if (p.audio) expect(has(`${id}/${p.audio}`), p.audio).toBe(true)
      if (p.audioGirl) expect(has(`${id}/${p.audioGirl}`), p.audioGirl).toBe(true)
      expect(p.image || p.placeholderPose).toBeTruthy()
      if (p.placeholderPose) expect(POSES.has(`${ROOT}looka/${p.placeholderPose}.png`), p.placeholderPose).toBe(true)
    }
    expect(has(`${id}/CREDITS.md`)).toBe(true)
  })

  it('looka-origin: Looka is female, the glasses are not medical, one look-far break, 3 questions', () => {
    const s = parseStory(storyJson('looka-origin'), 'looka-origin')
    const all = s.pages.flatMap((p) => pageText(p)).join(' ')
    expect(all).toContain('من غير مقاس')
    expect(all).not.toContain('جهاز لوحي')
    expect(s.pages.filter((p) => p.eyeBreak?.kind === 'look_far')).toHaveLength(1)
    expect(s.pages.filter((p) => p.question)).toHaveLength(3)
    // talks to a girl too (decision 2026-11-21)
    expect(s.pages.flatMap((p) => pageText(p, true)).join(' ')).toContain('تقعدي')
    expect(s.pages.find((p) => p.eyeBreak)!.eyeBreak!.textGirl).toContain('بصّي')
  })

  it('pageText / forChild use the girl text only when there is one', () => {
    const page = { lines: [{ who: 'looka' as const, text: 'بص', textGirl: 'بصّي' }, { who: 'narrator' as const, text: 'كان يا ما كان' }] }
    expect(pageText(page)).toEqual(['بص', 'كان يا ما كان'])
    expect(pageText(page, true)).toEqual(['بصّي', 'كان يا ما كان'])
    expect(forChild('برافو عليك', undefined, true)).toBe('برافو عليك')
  })

  it('loadStory fetches the package file and checks the id', async () => {
    const body = minimal()
    const fake = (async (url: string) => {
      expect(String(url)).toMatch(/stories\/test-story\/story\.json$/)
      return new Response(JSON.stringify(body))
    }) as typeof fetch
    expect((await loadStory('test-story', fake)).title).toBe('حكاية')
    expect(isPackageId('looka-origin')).toBe(true)
    expect(isPackageId('sw-1')).toBe(false)
  })
})
