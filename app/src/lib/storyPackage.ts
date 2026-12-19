// Story packages: assets/stories/<id>/story.json (+ images/, audio/, CREDITS.md next to it).
// The JSON is fetched at run time (assets/ is Vite's publicDir), checked by `parseStory`, and
// file paths inside it are relative to the package folder. Format documented in stories/README.md.
import type { MascotPose } from './asset.ts'

export type Speaker = 'narrator' | 'looka' | 'grandma' | 'child'

/** `textGirl`: the same line when it talks TO a girl («بص» → «بصّي»); absent = same for both. */
export type StoryLine = { who: Speaker; text: string; textGirl?: string }

export type StoryOption = {
  label: string
  /** a 3D icon name from assets/icons (picture question); text-only option when absent */
  icon?: string
  tone?: 'mint' | 'peach' | 'lilac'
}

export type StoryQuestion = {
  prompt: string
  options: StoryOption[]
  correct: number
  /** shown after a right / wrong tap */
  right: string
  wrong: string
  promptGirl?: string
  rightGirl?: string
  wrongGirl?: string
}

export type EyeBreakKind = 'close_eyes' | 'look_far'

export type EyeBreak = { kind: EyeBreakKind; seconds: number; text: string; textGirl?: string }

export type StoryPage = {
  lines: StoryLine[]
  /** picture, relative to the package folder; absent while the art is not made yet */
  image?: string
  /** Looka pose shown on the sky background while `image` is absent */
  placeholderPose?: MascotPose
  /** where the book printed its text on this (full-page) picture: [top, bottom] as fractions of its height */
  textAreas?: [number, number][]
  /** a colour taken from the picture behind the text: the bubbles are tinted with it */
  bubble?: string
  /** narration for the whole page, relative to the package folder (made by stories/tools/make_audio_gemini.py) */
  audio?: string
  /** narration with the girl lines (made only for pages that have one) */
  audioGirl?: string
  question?: StoryQuestion
  eyeBreak?: EyeBreak
}

/** One credit shown in the app (Menna 2026-11-22: every story names its source and author in the app). */
export type StoryCredit = { role: string; name: string }

export type StorySource = {
  /** 'original' = written for LOOKA; otherwise the library it comes from */
  kind: 'original' | 'storyweaver' | 'dadd' | 'other'
  url?: string
  license: string
  attribution: string
  /** shown in the reader's «عن الحكاية» card and on /credits: تأليف، رسوم، ترجمة، الناشر، تحويل للمصري… */
  credits: StoryCredit[]
}

export type StoryPackage = {
  id: string
  title: string
  ageMin: number
  ageMax: number
  category: string
  minutes: number
  source: StorySource
  /** human review of text (and later audio) before the story is shown to children */
  reviewed: boolean
  /** optional picture behind the text area of the reader (package-relative, e.g. 'images/bg.jpg') */
  background?: string
  /** two soft colours (top, bottom) taken from the story's own pictures: the page background behind the text */
  tint?: [string, string]
  /** the printed text was painted out of the pictures, so no white band is needed over it */
  textCleaned?: boolean
  pages: StoryPage[]
}

const SPEAKERS: readonly Speaker[] = ['narrator', 'looka', 'grandma', 'child']
const BREAKS: readonly EyeBreakKind[] = ['close_eyes', 'look_far']
const SOURCES = ['original', 'storyweaver', 'dadd', 'other'] as const
const TONES = ['mint', 'peach', 'lilac'] as const
const ID_RE = /^[a-z0-9][a-z0-9-]{1,40}$/

/** Relative file inside a package: no absolute paths, no `..`, no URLs. */
function safeRel(p: unknown, where: string): string {
  if (typeof p !== 'string' || p === '' || p.startsWith('/') || p.includes('..') || p.includes(':') || p.includes('\\')) {
    throw new Error(`${where}: bad file path ${JSON.stringify(p)}`)
  }
  return p
}

function str(v: unknown, where: string): string {
  if (typeof v !== 'string' || v.trim() === '') throw new Error(`${where}: text missing`)
  return v
}

function num(v: unknown, where: string, min: number, max: number): number {
  if (typeof v !== 'number' || !Number.isFinite(v) || v < min || v > max) throw new Error(`${where}: number ${min}..${max} expected`)
  return v
}

function obj(v: unknown, where: string): Record<string, unknown> {
  if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new Error(`${where}: object expected`)
  return v as Record<string, unknown>
}

function parseQuestion(v: unknown, where: string): StoryQuestion {
  const q = obj(v, where)
  if (!Array.isArray(q.options) || q.options.length < 2 || q.options.length > 4) throw new Error(`${where}: 2-4 options expected`)
  const options = q.options.map((o, i): StoryOption => {
    const r = obj(o, `${where}.options[${i}]`)
    const opt: StoryOption = { label: str(r.label, `${where}.options[${i}].label`) }
    if (r.icon !== undefined) opt.icon = str(r.icon, `${where}.options[${i}].icon`)
    if (r.tone !== undefined) {
      if (!TONES.includes(r.tone as (typeof TONES)[number])) throw new Error(`${where}.options[${i}]: bad tone`)
      opt.tone = r.tone as StoryOption['tone']
    }
    return opt
  })
  const correct = num(q.correct, `${where}.correct`, 0, options.length - 1)
  if (!Number.isInteger(correct)) throw new Error(`${where}.correct: integer expected`)
  const out: StoryQuestion = { prompt: str(q.prompt, `${where}.prompt`), options, correct, right: str(q.right, `${where}.right`), wrong: str(q.wrong, `${where}.wrong`) }
  for (const k of ['promptGirl', 'rightGirl', 'wrongGirl'] as const) if (q[k] !== undefined) out[k] = str(q[k], `${where}.${k}`)
  return out
}

function parsePage(v: unknown, where: string): StoryPage {
  const p = obj(v, where)
  if (!Array.isArray(p.lines) || p.lines.length === 0) throw new Error(`${where}: lines missing`)
  const page: StoryPage = {
    lines: p.lines.map((l, i) => {
      const r = obj(l, `${where}.lines[${i}]`)
      if (!SPEAKERS.includes(r.who as Speaker)) throw new Error(`${where}.lines[${i}]: bad speaker`)
      const line: StoryLine = { who: r.who as Speaker, text: str(r.text, `${where}.lines[${i}].text`) }
      if (r.textGirl !== undefined) line.textGirl = str(r.textGirl, `${where}.lines[${i}].textGirl`)
      return line
    }),
  }
  if (p.image !== undefined) page.image = safeRel(p.image, `${where}.image`)
  if (p.textAreas !== undefined) {
    const ok = Array.isArray(p.textAreas) && p.textAreas.every((a: unknown) => Array.isArray(a) && a.length === 2 && a.every((x) => typeof x === 'number' && x >= 0 && x <= 1) && (a[0] as number) < (a[1] as number))
    if (!ok) throw new Error(`${where}.textAreas: a list of [top, bottom] fractions`)
    page.textAreas = p.textAreas as [number, number][]
  }
  if (p.bubble !== undefined) {
    if (typeof p.bubble !== 'string' || !/^#[0-9a-fA-F]{6}$/.test(p.bubble)) throw new Error(`${where}.bubble: a colour like "#6626d8"`)
    page.bubble = p.bubble
  }
  if (p.placeholderPose !== undefined) page.placeholderPose = str(p.placeholderPose, `${where}.placeholderPose`) as MascotPose
  if (p.audio !== undefined) page.audio = safeRel(p.audio, `${where}.audio`)
  if (p.audioGirl !== undefined) page.audioGirl = safeRel(p.audioGirl, `${where}.audioGirl`)
  if (p.question !== undefined) page.question = parseQuestion(p.question, `${where}.question`)
  if (p.eyeBreak !== undefined) {
    const b = obj(p.eyeBreak, `${where}.eyeBreak`)
    if (!BREAKS.includes(b.kind as EyeBreakKind)) throw new Error(`${where}.eyeBreak: bad kind`)
    page.eyeBreak = { kind: b.kind as EyeBreakKind, seconds: num(b.seconds, `${where}.eyeBreak.seconds`, 3, 60), text: str(b.text, `${where}.eyeBreak.text`) }
    if (b.textGirl !== undefined) page.eyeBreak.textGirl = str(b.textGirl, `${where}.eyeBreak.textGirl`)
  }
  if (page.question && page.eyeBreak) throw new Error(`${where}: a page has a question OR an eye break, not both`)
  return page
}

/** Checks a story.json; throws an Error naming the first problem. */
export function parseStory(raw: unknown, expectedId?: string): StoryPackage {
  const s = obj(raw, 'story')
  const id = str(s.id, 'id')
  if (!ID_RE.test(id)) throw new Error('id: lower-case letters, digits and "-" only')
  if (expectedId !== undefined && id !== expectedId) throw new Error(`id: "${id}" but the folder is "${expectedId}"`)
  const src = obj(s.source, 'source')
  if (!SOURCES.includes(src.kind as (typeof SOURCES)[number])) throw new Error('source.kind: bad value')
  const source: StorySource = {
    kind: src.kind as StorySource['kind'],
    license: str(src.license, 'source.license'),
    attribution: str(src.attribution, 'source.attribution'),
    credits: [],
  }
  if (src.url !== undefined) source.url = str(src.url, 'source.url')
  if (source.kind !== 'original' && !source.url) throw new Error('source.url: needed for a story from a library')
  if (!Array.isArray(src.credits) || src.credits.length === 0) throw new Error('source.credits: at least one { role, name }')
  source.credits = src.credits.map((c, i) => {
    const r = obj(c, `source.credits[${i}]`)
    return { role: str(r.role, `source.credits[${i}].role`), name: str(r.name, `source.credits[${i}].name`) }
  })
  if (source.kind !== 'original' && !source.credits.some((c) => c.role.includes('تأليف'))) throw new Error('source.credits: a library story must name its author (role «تأليف»)')
  const ageMin = num(s.ageMin, 'ageMin', 3, 12)
  const ageMax = num(s.ageMax, 'ageMax', ageMin, 12)
  if (!Array.isArray(s.pages) || s.pages.length === 0) throw new Error('pages missing')
  if (typeof s.reviewed !== 'boolean') throw new Error('reviewed: true / false expected')
  const background = s.background === undefined ? undefined : str(s.background, 'background')
  if (background !== undefined && (background.includes('..') || background.startsWith('/'))) throw new Error('background: a path inside the package')
  let tint: [string, string] | undefined
  if (s.tint !== undefined) {
    const ok = (c: unknown) => typeof c === 'string' && /^#[0-9a-fA-F]{6}$/.test(c)
    if (!Array.isArray(s.tint) || s.tint.length !== 2 || !s.tint.every(ok)) throw new Error('tint: two colours like "#f5e6d5"')
    tint = [s.tint[0] as string, s.tint[1] as string]
  }
  return {
    id,
    title: str(s.title, 'title'),
    ageMin,
    ageMax,
    category: str(s.category, 'category'),
    minutes: num(s.minutes, 'minutes', 1, 30),
    source,
    reviewed: s.reviewed,
    ...(background !== undefined ? { background } : {}),
    ...(tint !== undefined ? { tint } : {}),
    ...(s.textCleaned === true ? { textCleaned: true } : {}),
    pages: s.pages.map((p, i) => parsePage(p, `pages[${i}]`)),
  }
}

/** URL of a file inside a package (paths were checked by parseStory). */
export function packageFile(id: string, rel: string): string {
  return `${import.meta.env.BASE_URL}stories/${id}/${rel}`
}

/** The page's lines for a boy (default) or a girl. */
export function pageText(page: StoryPage, girl = false): string[] {
  return page.lines.map((l) => (girl && l.textGirl ? l.textGirl : l.text))
}

/** A text with an optional girl version. */
export function forChild(text: string, textGirl: string | undefined, girl: boolean): string {
  return girl && textGirl ? textGirl : text
}

/** Ids of the packages shipped in assets/stories (keep in sync with the folders; a test checks it). */
export const PACKAGE_IDS = ['looka-origin', 'dadd-louis-braille', 'dadd-moon', 'dadd-why-not-read', 'dadd-letters', 'dadd-underwater-hero', 'dadd-hidden-wings'] as const

export function isPackageId(id: string | undefined): id is (typeof PACKAGE_IDS)[number] {
  return id !== undefined && (PACKAGE_IDS as readonly string[]).includes(id)
}

export async function loadStory(id: string, fetcher: typeof fetch = fetch): Promise<StoryPackage> {
  const res = await fetcher(packageFile(id, 'story.json'))
  if (!res.ok) throw new Error(`story ${id}: HTTP ${res.status}`)
  return parseStory(await res.json(), id)
}

/** storyweaver.org.in from https://storyweaver.org.in/ar/stories/123 */
export function siteName(url: string): string {
  try {
    return new URL(url).hostname.replace(/^www\./, '')
  } catch {
    return url
  }
}
