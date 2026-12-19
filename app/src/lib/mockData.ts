// MOCK data shown by the screens until the real sources exist (stories pipeline, child profile,
// schedules from the parent, map progress). Everything here is made up for the design and the
// demo; nothing is a measurement. Text in [brackets] is a placeholder from the design reference.
import type { ChipTone } from '../components/ui.tsx'

export type StoryCoverKind = 'plant' | 'night' | 'desert' | 'mountains' | 'friends'

export type Story = {
  id: string
  title: string
  tag: string
  tagTone: ChipTone
  minutes: number
  cover: StoryCoverKind
  /** real cover picture inside the package folder (e.g. 'images/cover.jpg'); shown instead of the drawn cover */
  coverImage?: string
  /** filter group in the library */
  group: 'stories' | 'learn' | 'science4' | 'social4'
  /** planned but not made yet: shown with «قريباً», cannot be opened */
  soon?: boolean
}

// Library v1 (decisions 2026-11-21 / 11-23): Looka's own story, 6 stories from مبادرة ض (CC BY-SA 4.0, retold in Egyptian Arabic;
// see assets/stories/dadd-*), 4 learning units for 6-7 years, and the Grade-4 lessons after the basics.
export const STORIES: Story[] = [
  // real package: assets/stories/looka-origin (text waiting for the team's review, pictures + audio not made yet)
  { id: 'looka-origin', title: 'لوكا وسر النضارة الدهبية', tag: 'حكاية لوكا', tagTone: 'teal', minutes: 6, cover: 'friends', coverImage: 'images/cover.jpg', group: 'stories' },
  // real package: assets/stories/dadd-louis-braille (مبادرة ض, CC BY-SA 4.0, retold in Egyptian Arabic; waiting for the team's review)
  { id: 'dadd-louis-braille', title: 'لويس برايل', tag: 'حكايات ملهمة', tagTone: 'purple', minutes: 7, cover: 'night', coverImage: 'images/cover.jpg', group: 'stories' },
  { id: 'dadd-moon', title: 'قصة القمر', tag: 'قبل النوم', tagTone: 'blue', minutes: 6, cover: 'night', coverImage: 'images/cover.jpg', group: 'stories' },
  { id: 'dadd-why-not-read', title: 'ليه مش بتقرا يا لؤي؟', tag: 'عن القراية', tagTone: 'orange', minutes: 7, cover: 'night', coverImage: 'images/cover.jpg', group: 'stories' },
  { id: 'dadd-letters', title: 'مغامرات الحروف', tag: 'حروف', tagTone: 'yellow', minutes: 6, cover: 'night', coverImage: 'images/cover.jpg', group: 'stories' },
  { id: 'dadd-underwater-hero', title: 'بطل تحت الماء', tag: 'مغامرة', tagTone: 'teal', minutes: 8, cover: 'night', coverImage: 'images/cover.jpg', group: 'stories' },
  { id: 'dadd-hidden-wings', title: 'أجنحتي الخفية', tag: 'مشاعر', tagTone: 'pink', minutes: 7, cover: 'night', coverImage: 'images/cover.jpg', group: 'stories' },
  { id: 'learn-alef', title: 'حديقة حرف الألف', tag: 'حروف', tagTone: 'yellow', minutes: 3, cover: 'plant', group: 'learn', soon: true },
  { id: 'learn-baa', title: 'البالونة الزرقا: حرف الباء', tag: 'حروف', tagTone: 'yellow', minutes: 3, cover: 'mountains', group: 'learn', soon: true },
  { id: 'learn-num5', title: 'حديقة الزهور: الأرقام من 1 لـ 5', tag: 'أرقام', tagTone: 'blue', minutes: 3, cover: 'plant', group: 'learn', soon: true },
  { id: 'learn-num10', title: 'جسر النجوم: الأرقام من 1 لـ 10', tag: 'أرقام', tagTone: 'blue', minutes: 4, cover: 'night', group: 'learn', soon: true },
  { id: 'plant', title: 'النبات الجعان', tag: 'علوم رابعة', tagTone: 'teal', minutes: 4, cover: 'plant', group: 'science4', soon: true },
  { id: 'social-1', title: '[درس دراسات رابعة]', tag: 'دراسات رابعة', tagTone: 'blue', minutes: 5, cover: 'mountains', group: 'social4', soon: true },
]

export const LIBRARY_FILTERS = [
  { id: 'all', label: 'الكل' },
  { id: 'stories', label: 'حكايات' },
  { id: 'learn', label: 'حروف وأرقام' },
  { id: 'science4', label: 'علوم رابعة' },
  { id: 'social4', label: 'دراسات رابعة' },
] as const
export type LibraryFilter = (typeof LIBRARY_FILTERS)[number]['id']

export function filterStories(stories: Story[], filter: LibraryFilter): Story[] {
  return filter === 'all' ? stories : stories.filter((s) => s.group === filter)
}

/** The child's day (mock). */
export const TODAY = {
  childName: '[اسم الطفل]',
  /** stars: shown because the design has them; what earns a star is NOT decided yet
   *  (see PROJECT.md decision 2026-11-03 "semester kingdoms"). */
  stars: 24,
  eyeBreaksDone: 3,
  continueStoryId: 'plant',
}

/** Adventure map progress (mock). The map picture has 6 stations (the last one is the castle). */
export const MAP = {
  total: 6,
  current: 3, // 1-based: stations 1-2 done, 3 = "انت هنا"
  next: {
    task: 'ذاكر درس البناء الضوئي من الكتاب، وماما أو بابا يأكّدوا',
    treasure: 'نزرع نبتة حقيقية سوا',
  },
}

