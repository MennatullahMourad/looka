import type { ReactNode } from 'react'
import type { MascotPose } from '../lib/asset.ts'
import { Card, Mascot } from './ui.tsx'
import { ScreenShell, type NavKind } from './ScreenShell.tsx'

/** A screen that is designed in docs/DESIGN.md but not built yet. */
export function Placeholder({
  title,
  text = 'الشاشة دي لسه بنجهّزها.',
  pose = 'think',
  nav = 'child',
  children,
}: {
  title: string
  text?: string
  pose?: MascotPose
  nav?: NavKind
  children?: ReactNode
}) {
  return (
    <ScreenShell nav={nav}>
      <Card className="placeholder">
        <Mascot pose={pose} size={140} />
        <h1>{title}</h1>
        <p>{text}</p>
        {children}
      </Card>
    </ScreenShell>
  )
}
