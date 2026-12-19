import { Link } from 'react-router-dom'
import type { Story } from '../lib/mockData.ts'
import { packageFile } from '../lib/storyPackage.ts'
import { Icon } from './icons.tsx'
import { StoryCover } from './StoryCover.tsx'
import { Chip } from './ui.tsx'

/** A story row (design board: "القصص"): cover, title, tags, round teal arrow.
 *  Stories not made yet are shown with «قريباً» and cannot be opened. */
export function StoryRow({ story }: { story: Story }) {
  const body = (
    <>
      <span className="storyrow__cover">
        {story.coverImage ? (
          <img src={packageFile(story.id, story.coverImage)} alt="" style={{ width: '100%', height: '100%', objectFit: 'cover', objectPosition: 'top' }} />
        ) : (
          <StoryCover kind={story.cover} />
        )}
      </span>
      <span className="storyrow__body">
        <span className="storyrow__title">{story.title}</span>
        <span style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
          <Chip tone={story.tagTone}>{story.tag}</Chip>
          <span className="small muted">{story.minutes} د</span>
          {story.soon && <span className="chip chip--yellow">قريباً</span>}
        </span>
      </span>
      {!story.soon && (
        <span
          aria-hidden="true"
          style={{ flex: 'none', width: 34, height: 34, borderRadius: '50%', background: 'var(--teal)', color: '#fff', display: 'grid', placeItems: 'center' }}
        >
          <Icon name="arrow" size={18} strokeWidth={3} />
        </span>
      )}
    </>
  )
  if (story.soon) {
    return (
      <div className="storyrow storyrow--locked" aria-label={`${story.title}، قريباً`}>
        {body}
      </div>
    )
  }
  return (
    <Link className="storyrow tap" to={`/reader/${story.id}`}>
      {body}
    </Link>
  )
}
