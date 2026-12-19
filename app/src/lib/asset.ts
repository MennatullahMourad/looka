/**
 * URL of a file under the repo-level `assets/` folder (served as Vite's publicDir).
 * asset('looka/wave.png'), asset('backgrounds/sky.jpg'), asset('icons/book.png').
 */
export function asset(path: string): string {
  return `${import.meta.env.BASE_URL}${path.replace(/^\/+/, '')}`
}

export type MascotPose =
  | 'full'
  | 'front'
  | 'side'
  | 'happy'
  | 'think'
  | 'wave'
  | 'island'
  | 'clock'
  | 'stop'
  | 'read'
  | 'sleep'
  | 'star'
  | 'thumbs'
  | 'sign'
  | 'headphones'
  | 'question'
  | 'surprised'
  | 'love'
  | 'peek'
