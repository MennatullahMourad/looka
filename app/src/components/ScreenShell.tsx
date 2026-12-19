import type { ReactNode } from 'react'
import { NavLink } from 'react-router-dom'
import { asset } from '../lib/asset.ts'
import { Icon, type IconName } from './icons.tsx'

export type NavKind = 'child' | 'parent' | 'none'
/** sky = the sky picture with floating islands (child app, default) · plain = sky color only
 *  (the map draws its own picture) · parent = parent view · night = lock / transition ·
 *  overlay = an alert shown over another app (dimmed sky) */
export type Background = 'sky' | 'plain' | 'parent' | 'night' | 'overlay'

// Design board: child nav الرئيسية · الحكايات · الخريطة · المزيد; parent nav الرئيسية · التقارير ·
// الرقم السري (the board shows Home · Reports · Settings).
const NAV: Record<Exclude<NavKind, 'none'>, { to: string; label: string; icon: IconName }[]> = {
  child: [
    { to: '/home', label: 'الرئيسية', icon: 'home' },
    { to: '/library', label: 'الحكايات', icon: 'book' },
    { to: '/map', label: 'الخريطة', icon: 'pin' },
    { to: '/more', label: 'المزيد', icon: 'user2' },
  ],
  parent: [
    { to: '/parent', label: 'الرئيسية', icon: 'home' },
    { to: '/parent/reports', label: 'التقارير', icon: 'chart' },
    { to: '/parent/settings', label: 'الإعدادات', icon: 'gear' },
  ],
}

export function BottomNav({ kind }: { kind: Exclude<NavKind, 'none'> }) {
  return (
    <nav className="nav" aria-label={kind === 'child' ? 'القائمة' : 'قائمة الأهل'}>
      {NAV[kind].map((item) => (
        <NavLink
          key={item.to}
          to={item.to}
          end
          className={({ isActive }) => `nav__item${isActive ? ' nav__item--active' : ''}`}
        >
          <Icon name={item.icon} />
          {item.label}
        </NavLink>
      ))}
    </nav>
  )
}

export function ScreenShell({
  children,
  nav = 'child',
  background,
  center = false,
  backgroundImage,
  backgroundCss,
}: {
  children: ReactNode
  nav?: NavKind
  background?: Background
  center?: boolean
  /** a picture URL that replaces the background (e.g. a story's own sky) */
  backgroundImage?: string
  /** a CSS background (e.g. a story's soft gradient) that replaces the sky */
  backgroundCss?: string
}) {
  const bg = background ?? (nav === 'parent' ? 'parent' : 'sky')
  const classes = ['screen', `screen--${bg}`]
  if (nav !== 'none') classes.push('screen--with-nav')
  const sky = `url(${asset('backgrounds/sky.jpg')})`
  const picture =
    bg === 'sky'
      ? { backgroundImage: sky }
      : bg === 'overlay'
        ? { backgroundImage: `linear-gradient(var(--overlay), var(--overlay)), ${sky}` }
        : undefined
  const style = backgroundCss ? { background: backgroundCss } : backgroundImage ? { backgroundImage: `url(${backgroundImage})`, backgroundSize: 'cover', backgroundPosition: 'center bottom', backgroundAttachment: 'fixed' as const } : picture
  return (
    <div className={classes.join(' ')} style={style}>
      <main className={`screen__body${center ? ' screen__body--center' : ''}`}>{children}</main>
      {nav !== 'none' && <BottomNav kind={nav} />}
    </div>
  )
}
