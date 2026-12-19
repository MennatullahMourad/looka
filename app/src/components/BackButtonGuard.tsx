// Android hardware Back (Capacitor). Rules in eye/backRule.ts: nothing on the lock, the transition
// assistant and the rest alerts; elsewhere back when there is history, else leave the app.
// The path comes from the router (HashRouter), not window.location.pathname.
import { App as CapApp } from '@capacitor/app'
import { Capacitor } from '@capacitor/core'
import { useEffect, useRef } from 'react'
import { useLocation, useNavigate } from 'react-router-dom'
import { backAction } from '../eye/backRule.ts'

export function BackButtonGuard() {
  const navigate = useNavigate()
  const { pathname, key } = useLocation()
  const latest = useRef({ pathname, hasHistory: key !== 'default' })
  latest.current = { pathname, hasHistory: key !== 'default' }

  useEffect(() => {
    if (!Capacitor.isNativePlatform()) return
    const handle = CapApp.addListener('backButton', () => {
      const action = backAction(latest.current.pathname, latest.current.hasHistory)
      if (action === 'back') navigate(-1)
      else if (action === 'exit') void CapApp.exitApp()
    })
    return () => {
      void handle.then((h) => h.remove())
    }
  }, [navigate])

  return null
}
