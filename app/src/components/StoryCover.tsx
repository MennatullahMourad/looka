// Placeholder story covers drawn like the design reference (docs/design). The real covers will
// be the StoryWeaver illustrations (CC BY 4.0, credit each story).
import type { ReactNode } from 'react'
import type { StoryCoverKind } from '../lib/mockData.ts'

const COVERS: Record<StoryCoverKind, { bg: string; art: ReactNode }> = {
  plant: {
    bg: 'linear-gradient(180deg, #BFE6F7, #E6F7F2)',
    art: (
      <>
        <circle cx="126" cy="24" r="13" fill="#FFD66B" />
        <ellipse cx="46" cy="100" rx="76" ry="32" fill="#8FD3A7" />
        <ellipse cx="132" cy="104" rx="66" ry="32" fill="#6CC293" />
        <rect x="72" y="40" width="6" height="30" rx="3" fill="#3E8E5E" />
        <ellipse cx="75" cy="37" rx="13" ry="9" fill="#4FB37A" />
      </>
    ),
  },
  night: {
    bg: 'linear-gradient(180deg, #2B3F86, #4C5FB0)',
    art: (
      <>
        <circle cx="40" cy="28" r="15" fill="#FFE9A8" />
        <circle cx="47" cy="23" r="13" fill="#2B3F86" />
        <circle cx="104" cy="18" r="2" fill="#FFF" />
        <circle cx="134" cy="40" r="2" fill="#FFF" />
        <ellipse cx="80" cy="106" rx="104" ry="34" fill="#22306B" />
      </>
    ),
  },
  desert: {
    bg: 'linear-gradient(180deg, #FFE3B8, #FFF3DA)',
    art: (
      <>
        <circle cx="34" cy="26" r="13" fill="#FFB44C" />
        <ellipse cx="80" cy="104" rx="100" ry="34" fill="#F2C987" />
        <path d="M96 70 L112 40 L128 70 Z" fill="#E09F4C" />
      </>
    ),
  },
  mountains: {
    bg: 'linear-gradient(180deg, #D5ECF5, #EAF4EC)',
    art: (
      <>
        <path d="M20 80 L56 36 L80 60 L104 30 L140 80 Z" fill="#9CC9B4" />
        <ellipse cx="80" cy="100" rx="100" ry="26" fill="#7DB8E0" />
      </>
    ),
  },
  friends: {
    bg: 'linear-gradient(180deg, #F5D9EC, #FBEFF6)',
    art: (
      <>
        <circle cx="80" cy="44" r="18" fill="#E7A8CF" />
        <ellipse cx="80" cy="104" rx="100" ry="30" fill="#D58DBE" />
      </>
    ),
  },
}

export function StoryCover({ kind, height = 92 }: { kind: StoryCoverKind; height?: number }) {
  const cover = COVERS[kind]
  return (
    <div className="story__cover" style={{ background: cover.bg, height }}>
      <svg aria-hidden="true" viewBox="0 0 160 92" preserveAspectRatio="xMidYMax slice">
        {cover.art}
      </svg>
    </div>
  )
}
