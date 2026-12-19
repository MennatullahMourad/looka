// Looka's spoken alerts with variants (approved by Menna 2026-11-23): the texts live in
// assets/voice/lines.json (the same file the audio script reads), so the screen always shows the
// sentence the child hears. `<id>` = boy (or not answered), `<id>_girl` = girl; no `_girl` = same words.
// Families: too_close / low_blink / long_stare / eyes_tired / rest_done / break_sleep / lock_study /
// lock_sleep have 4 variants (_1.._4), picked at random but never the same one twice in a row;
// break_study has one; soon_study / soon_sleep have one line per stage (_30, _15, _10, _5 minutes before).
const FILE = import.meta.glob('../../../assets/voice/lines.json', { eager: true, import: 'default' })
export const LINES: Record<string, string> = (Object.values(FILE)[0] as { lines: Record<string, string> }).lines

export type VariantFamily =
  | 'too_close' | 'low_blink' | 'long_stare' | 'eyes_tired' | 'rest_done'
  | 'break_study' | 'break_sleep' | 'lock_study' | 'lock_sleep'
export const STAGES = [30, 15, 10, 5] as const
export type Stage = (typeof STAGES)[number]

/** A few words carry a vowel in lines.json so the boy and girl forms are SPOKEN right; the screen shows them without (shadda kept). */
export function screenText(s: string): string {
  return s.replace(/[ً-ِْ]/g, '')
}

/** Clip ids of a family (boy / shared ids, in order). */
export function variantsOf(family: VariantFamily): string[] {
  if (LINES[family] !== undefined) return [family]
  return Object.keys(LINES).filter((k) => new RegExp(`^${family}_\\d$`).test(k)).sort()
}

const last = new Map<VariantFamily, string>()
/** Random variant, never the same as the previous one of this family (while the app runs). */
export function pickVariant(family: VariantFamily, random: () => number = Math.random): string {
  const all = variantsOf(family)
  const pool = all.length > 1 ? all.filter((id) => id !== last.get(family)) : all
  const id = pool[Math.min(pool.length - 1, Math.floor(random() * pool.length))] ?? all[0] ?? family
  last.set(family, id)
  return id
}

/** The file to play: the girl version when there is one. */
export function clipFor(id: string, girl: boolean): string {
  return girl && LINES[`${id}_girl`] !== undefined ? `${id}_girl` : id
}

/** The sentence to show for a clip id (girl version when there is one), without the audio-only vowels. */
export function lineFor(id: string, girl: boolean): string {
  return screenText(LINES[clipFor(id, girl)] ?? '')
}

export function stageId(kind: 'study' | 'sleep', stage: Stage): string {
  return `soon_${kind}_${stage}`
}
