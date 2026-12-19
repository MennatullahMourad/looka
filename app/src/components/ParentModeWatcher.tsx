// Parent mode closes as soon as the child's own screens open again (Menna 2026-11-28): a parent who hands the
// phone back does not leave the settings open for the child. Screens a parent opens from «للتجربة» (alerts,
// transition, reward) and calibration keep it open.
import { useEffect } from 'react'
import { useLocation } from 'react-router-dom'
import { isChildScreen, parentMode } from '../lib/parentMode.ts'

export function ParentModeWatcher() {
  const { pathname } = useLocation()
  useEffect(() => {
    if (isChildScreen(pathname)) parentMode.close()
  }, [pathname])
  return null
}
