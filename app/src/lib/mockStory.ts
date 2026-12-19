// MOCK story for the library rows that have no real package yet ([حكاية 1], ...). Same format as a
// real package (lib/storyPackage.ts) so the reader has one code path. No pictures: it shows Looka on
// the sky background. Real stories live in assets/stories/<id>/story.json.
import type { StoryPackage } from './storyPackage.ts'

export const MOCK_STORY: StoryPackage = {
  id: 'mock',
  title: 'نجوم الليل',
  ageMin: 6,
  ageMax: 12,
  category: 'تجربة',
  minutes: 1,
  reviewed: false,
  source: { kind: 'original', license: 'placeholder', attribution: 'نص تجريبي للتصميم بس', credits: [{ role: 'نص تجريبي', name: 'فريق LOOKA' }] },
  pages: [
    { placeholderPose: 'sleep', lines: [{ who: 'narrator', text: 'في ليلة هادية، خرجت ليلى تتمشى في الغابة، ولقت صاحب صغير بينوّر.' }] },
    {
      placeholderPose: 'question',
      lines: [{ who: 'narrator', text: 'بصّ على النجوم! منورة أوي الليلة. تقدر تلاقي حاجة خضرا بعيد؟' }],
      question: {
        prompt: 'إيه اللي شايفه؟',
        options: [
          { icon: 'tree', label: 'شجرة', tone: 'mint' },
          { icon: 'star', label: 'نجمة', tone: 'peach' },
          { icon: 'bird', label: 'عصفورة', tone: 'lilac' },
        ],
        correct: 0,
        right: 'برافو! لقيت الشجرة الخضرا',
        wrong: 'قرّبت! دوّر تاني على حاجة خضرا',
      },
    },
    {
      placeholderPose: 'sleep',
      lines: [{ who: 'narrator', text: 'ليلى غمّضت عينيها شوية عشان ترتاح. يلا نعمل زيها!' }],
      eyeBreak: { kind: 'close_eyes', seconds: 5, text: 'غمّض عينك وعدّ معايا لـ5' },
    },
  ],
}
