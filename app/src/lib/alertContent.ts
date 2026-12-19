// Text, length and mascot pose of each rest alert (Egyptian Arabic, for children).
// The lengths are MOCK values chosen for the demo - not in CONTRACT v0.1 and not decided in
// PROJECT.md (docs/IDEA.md only says "a rest timer, e.g. wait one minute"). The copy gives
// a habit to practise; it does not say anything about the child's eye health.
import type { RestAlertKind } from '../eye/alertRouting.ts'
import type { MascotPose } from './asset.ts'

/** The same text for a boy and for a girl (decision 2026-11-21); pick with lib/profile.ts `g`. */
export type Gendered = { boy: string; girl: string }

export type RestContent = {
  title: Gendered
  body: Gendered
  seconds: number // how long the child waits before "continue" works
  pose: MascotPose
}

export const REST_CONTENT: Record<RestAlertKind, RestContent> = {
  low_blink: {
    title: { boy: 'متنساش ترمش', girl: 'متنسيش ترمشي' }, // in-app full screen only from «More» (preview); events show a banner
    body: { boy: 'ارمش براحة وبشويش لحد ما العدّاد يخلّص.', girl: 'ارمشي براحة وبشويش لحد ما العدّاد يخلّص.' },
    seconds: 10,
    pose: 'think',
  },
  long_stare: {
    title: { boy: 'بص بعيد شوية', girl: 'بصّي بعيد شوية' },
    body: { boy: 'بص على حاجة بعيدة في الأوضة لحد ما العدّاد يخلّص.', girl: 'بصّي على حاجة بعيدة في الأوضة لحد ما العدّاد يخلّص.' },
    seconds: 20,
    pose: 'side',
  },
  eyes_tired: {
    title: { boy: 'عينيك محتاجة راحة', girl: 'عينيكي محتاجة راحة' },
    body: { boy: 'اقفل عينيك أو بص بعيد لحد ما العدّاد يخلّص، وبعدها كمّل.', girl: 'اقفلي عينيكي أو بصّي بعيد لحد ما العدّاد يخلّص، وبعدها كمّلي.' },
    seconds: 60,
    pose: 'sleep',
  },
}

export const REST_DONE_TEXT: Gendered = { boy: 'خلّصنا! برافو عليك.', girl: 'خلّصنا! برافو عليكي.' }
export const REST_WAIT_LABEL: Gendered = { boy: 'استنى شوية', girl: 'استني شوية' }
export const REST_CONTINUE_LABEL = 'تمام!'

// Too-close alert (design reference: "تنبيه القرب فوق اللعبة"). The rest timer length is a MOCK
// value taken from the design (0:45); not in CONTRACT v0.1 and not decided in PROJECT.md.
export const TOO_CLOSE_REST_SECONDS = 45

// ---- T5 (alert policy, Menna 2026-11-28) ----

/** Short banner texts for hints (the banner has no countdown). */
export const HINT_TEXT: Record<'too_close' | 'low_blink' | 'long_stare' | 'eyes_tired', Gendered> = {
  too_close: { boy: 'ابعد شوية عن الشاشة 👋', girl: 'ابعدي شوية عن الشاشة 👋' },
  low_blink: { boy: 'متنساش ترمش 👀', girl: 'متنسيش ترمشي 👀' },
  long_stare: { boy: 'بص على حاجة بعيدة شوية 👀', girl: 'بصّي على حاجة بعيدة شوية 👀' },
  eyes_tired: { boy: 'ريّح عينيك شوية، غمّضهم ثواني 😌', girl: 'ريّحي عينيكي شوية، غمّضيهم ثواني 😌' },
}

/** Shown when the child moved back from a full-screen too_close alert (no stars: decision 2026-11-03). */
export const PRAISE_TEXT: Gendered = { boy: 'برافو عليك! كده عينيك مرتاحة 👏', girl: 'برافو عليكي! كده عينيكي مرتاحة 👏' }

/** Break activities (2 minutes, away from the screen); the policy rotates them (BREAK_ACTIVITY_COUNT = 5). */
export const BREAK_ACTIVITIES: Gendered[] = [
  { boy: 'قوم اتمطّع وارفع إيديك لفوق، وخد نفس عميق.', girl: 'قومي اتمطّعي وارفعي إيديكي لفوق، وخدي نفس عميق.' },
  { boy: 'بص على أبعد حاجة في الأوضة، وقول لونها بصوت عالي.', girl: 'بصّي على أبعد حاجة في الأوضة، وقولي لونها بصوت عالي.' },
  { boy: 'غمّض عينيك واسمع الأصوات اللي حواليك. سمعت كام صوت؟', girl: 'غمّضي عينيكي واسمعي الأصوات اللي حواليكي. سمعتي كام صوت؟' },
  { boy: 'قوم اشرب كوباية مياه وارجع.', girl: 'قومي اشربي كوباية مياه وارجعي.' },
  { boy: 'حط إيديك على عينيك من غير ما تضغط، واتنفس براحة 5 مرات.', girl: 'حطي إيديكي على عينيكي من غير ما تضغطي، واتنفسي براحة 5 مرات.' },
]
export const BREAK_TITLE: Gendered = { boy: 'يلا نرتاح دقيقتين!', girl: 'يلا نرتاح دقيقتين!' }

/** Looka's eye battery when it runs low (Menna 2026-11-28): Looka speaks for both of us («عنينا»). */
export const BATTERY_LINES: Record<'tired' | 'empty' | 'sleepSoon', string> = {
  sleepSoon: 'وقت النوم قرب، يلا نريّح عنينا', // last 10 min before sleep (dimming), whatever the level
  tired: 'عنينا تعبت، يلا نريّح شوية',
  empty: 'بطاريتي خلصت! يلا نشحنها واحنا بنريّح عنينا',
}

/** v2 long break (5 min, eye/longBreak.ts); same words as the Android overlay (OverlayState.kt "long_break"). */
export const LONG_BREAK_TEXT = {
  title: { boy: 'بطاريتي خلصت خالص! يلا نريّح 5 دقايق', girl: 'بطاريتي خلصت خالص! يلا نريّح 5 دقايق' } as Gendered,
  body: { boy: 'سيب الموبايل وريّح عينيك، ولما العدّاد يخلص نكمّل سوا.', girl: 'سيبي الموبايل وريّحي عينيكي، ولما العدّاد يخلص نكمّل سوا.' } as Gendered,
}
