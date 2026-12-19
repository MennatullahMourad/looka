import type { EyeReason } from '../eye/types.ts'

/** Child-friendly (Egyptian Arabic) text for why Looka cannot read the eyes right now. */
export const REASON_TEXT: Record<EyeReason, string> = {
  no_face: 'وشك مش ظاهر في الكاميرا',
  head_angle: 'عدّل راسك شوية عشان أشوفك',
  dark: 'المكان ضلمة شوية',
  blur: 'الصورة مهزوزة، ثبّت الموبايل',
  reflection: 'فيه انعكاس على النظارة',
}

export const VISUAL_LOAD_TEXT = {
  low: 'خفيف',
  medium: 'متوسط',
  high: 'عالي',
} as const
