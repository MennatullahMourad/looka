// «عن الحكاية»: who wrote, drew, translated / adapted the story, its source and licence
// (Menna 2026-11-22: every story names its source and author inside the app). Used in the reader
// and on /credits. The text comes from story.json → source (checked by parseStory).
import { siteName, type StoryPackage } from '../lib/storyPackage.ts'

/** Link to the licence text, which CC 4.0 asks for next to the licence name. */
const LICENCE_URLS: Record<string, string> = {
  'CC BY-SA 4.0': 'https://creativecommons.org/licenses/by-sa/4.0/',
}

/** Shown to the child (reader): the author(s) and the website, nothing more (Menna 2026-11-23, «احقاقاً للحق»).
 *  `full` (the /credits page) adds the licence notice and the "changed by" line that CC BY / BY-SA require. */
export function StoryCredits({ story, full = false }: { story: StoryPackage; full?: boolean }) {
  const { source } = story
  const site = source.url ? siteName(source.url) : null
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 6, textAlign: 'start' }}>
      <p style={{ fontSize: 18, fontWeight: 800, color: 'var(--blue-title)' }}>{story.title}</p>
      {source.credits.map((c, i) => (
        <p key={i} style={{ fontWeight: 700, unicodeBidi: 'plaintext' }}>
          <span style={{ color: 'var(--muted)', fontWeight: 800 }}>{c.role}: </span>
          {c.name}
        </p>
      ))}
      {site && (
        <p style={{ fontWeight: 700 }}>
          <span style={{ color: 'var(--muted)', fontWeight: 800 }}>المصدر: </span>
          <span dir="ltr">{site}</span>
        </p>
      )}
      {full && story.pages.some((p) => p.audio) && (
        <p style={{ fontWeight: 700, unicodeBidi: 'plaintext' }}>
          <span style={{ color: 'var(--muted)', fontWeight: 800 }}>السرد الصوتي: </span>
          فريق لوكا (بصوت ذكاء اصطناعي)
        </p>
      )}
      {full && source.kind !== 'original' && (
        <>
          <p className="small muted">{source.attribution}</p>
          <p className="small muted" style={{ unicodeBidi: 'plaintext' }}>
            الرخصة: {source.license}
            {LICENCE_URLS[source.license] && (
              <>
                {' '}
                <a href={LICENCE_URLS[source.license]} target="_blank" rel="noreferrer" dir="ltr">
                  {LICENCE_URLS[source.license]}
                </a>
              </>
            )}
          </p>
          {source.url && (
            <p className="small muted" dir="ltr" style={{ wordBreak: 'break-all', textAlign: 'start' }}>
              {source.url}
            </p>
          )}
        </>
      )}
    </div>
  )
}
