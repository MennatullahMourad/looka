import type { ButtonHTMLAttributes, CSSProperties, ReactNode } from 'react'
import { Link, type LinkProps } from 'react-router-dom'
import { asset, type MascotPose } from '../lib/asset.ts'
import { formatClock, ringDegrees } from '../lib/countdown.ts'
import { count, W } from '../lib/arabicCount.ts'

type Variant = 'primary' | 'blue' | 'yellow' | 'purple' | 'outline' | 'plain'

const btnClass = (variant: Variant, block?: boolean, small?: boolean) =>
  `btn btn--${variant}${block ? ' btn--block' : ''}${small ? ' btn--small' : ''}`

type BtnExtra = { variant?: Variant; block?: boolean; small?: boolean }

export function Button({
  variant = 'primary',
  block,
  small,
  className,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & BtnExtra) {
  return (
    <button
      type="button"
      className={`${btnClass(variant, block, small)}${className ? ` ${className}` : ''}`}
      {...rest}
    />
  )
}

export function LinkButton({
  variant = 'primary',
  block,
  small,
  className,
  ...rest
}: LinkProps & BtnExtra) {
  return (
    <Link
      className={`${btnClass(variant, block, small)}${className ? ` ${className}` : ''}`}
      {...rest}
    />
  )
}

export function Card({
  children,
  className,
  style,
}: {
  children: ReactNode
  className?: string
  style?: CSSProperties
}) {
  return (
    <div className={`card${className ? ` ${className}` : ''}`} style={style}>
      {children}
    </div>
  )
}

export type ChipTone = 'teal' | 'purple' | 'orange' | 'blue' | 'pink' | 'yellow'

export function Chip({ children, tone = 'teal' }: { children: ReactNode; tone?: ChipTone }) {
  return <span className={`chip${tone === 'teal' ? '' : ` chip--${tone}`}`}>{children}</span>
}

/** Timer ring (docs/design): the colored part = the time that is left; m:ss in Fredoka. */
export function TimerRing({
  remaining,
  total,
  size = 96,
  night = false,
}: {
  remaining: number
  total: number
  size?: number
  night?: boolean
}) {
  const style = {
    '--ring-deg': `${ringDegrees(remaining, total)}deg`,
    '--ring-size': `${size}px`,
  } as CSSProperties
  return (
    <div
      className={`ring${night ? ' ring--night' : ''}`}
      style={style}
      role="timer"
      aria-label={`فاضل ${count(remaining, W.second)}`}
    >
      <span className="ring__num num">{formatClock(remaining)}</span>
    </div>
  )
}

/** Looka the owl. Poses and where to use them: docs/DESIGN.md -> Assets. */
export function Mascot({
  pose,
  size = 160,
  alt = 'لوكا',
}: {
  pose: MascotPose
  size?: number
  alt?: string
}) {
  return <img className="mascot" src={asset(`looka/${pose}.png`)} alt={alt} width={size} height={size} />
}

/** A 3D icon from assets/icons (the team's icon set, see docs/DESIGN.md). Decorative by default. */
export function Icon3D({ name, size = 48, alt = '' }: { name: string; size?: number; alt?: string }) {
  return (
    <img
      className="icon3d"
      src={asset(`icons/${name}.png`)}
      alt={alt}
      aria-hidden={alt === '' ? true : undefined}
      width={size}
      height={size}
    />
  )
}
