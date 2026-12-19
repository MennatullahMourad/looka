// Counting in Egyptian Arabic (Menna 2026-11-29): 1 «مرة واحدة», 2 «مرتين», 3–10 «3 مرات», 11+ «11 مرة».
export type CountWord = { one: string; two: string; few: string; many: string }

export const W = {
  marra: { one: 'مرة واحدة', two: 'مرتين', few: 'مرات', many: 'مرة' },
  minute: { one: 'دقيقة واحدة', two: 'دقيقتين', few: 'دقايق', many: 'دقيقة' },
  hour: { one: 'ساعة واحدة', two: 'ساعتين', few: 'ساعات', many: 'ساعة' },
  second: { one: 'ثانية واحدة', two: 'ثانيتين', few: 'ثواني', many: 'ثانية' },
  rest: { one: 'استراحة واحدة', two: 'استراحتين', few: 'استراحات', many: 'استراحة' },
  story: { one: 'حكاية واحدة', two: 'حكايتين', few: 'حكايات', many: 'حكاية' },
  blink: { one: 'رمشة واحدة', two: 'رمشتين', few: 'رمشات', many: 'رمشة' },
} satisfies Record<string, CountWord>

/** «مرتين», «3 مرات», «11 مرة» … (0 is «0 مرة») */
export function count(n: number, w: CountWord): string {
  if (n === 1) return w.one
  if (n === 2) return w.two
  if (n >= 3 && n <= 10) return `${n} ${w.few}`
  return `${n} ${w.many}`
}
