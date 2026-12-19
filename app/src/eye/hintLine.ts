// Looka's too_close line and the alert policy's clock (decision 2026-11-28): the full screen counts from the end of
// the line. The same two calls Kotlin makes around VoicePlayer.play (OverlayManager.kt).
import { playVoice, stopVoice } from '../lib/voice.ts'

export type HintLineSink = { hintLineStarted(): void; hintLineEnded(): void }

/** Speaks the hint line and tells `sink` when it starts and ends. `sink` null = no web policy (Android plugin). */
export function speakHintLine(
  sink: HintLineSink | null,
  clip: string,
  make?: (src: string) => HTMLAudioElement,
  gender?: '' | 'boy' | 'girl',
): void {
  stopVoice() // first: ends an older clip's callback before this line is marked as started
  sink?.hintLineStarted()
  playVoice(clip, make, gender, () => sink?.hintLineEnded())
}
