// «الوضع الليلي» (Menna 2026-11-28): saved on the phone, applied to <html data-theme>.
// «تلقائي» (Menna 2026-11-28): dark from sunset to sunrise. Sun times are computed for Cairo
// (NOAA approximation) — no location permission needed; across Egypt the error is ~15 minutes.
import { useSyncExternalStore } from 'react'

export type ThemeMode = 'day' | 'night' | 'auto'

const KEY = 'looka.theme.v1'
const LAT = 30.04
const LON = 31.24
const RAD = Math.PI / 180

/** Sunrise and sunset for that UTC day, in minutes after 00:00 UTC. */
export function sunTimesUtc(date: Date, lat = LAT, lon = LON): { rise: number; set: number } {
  const start = Date.UTC(date.getUTCFullYear(), 0, 1)
  const day = Math.floor((date.getTime() - start) / 86_400_000) // 0-based day of year
  const g = ((2 * Math.PI) / 365) * day
  const eq = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g))
  const decl = 0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g) + 0.000907 * Math.sin(2 * g) - 0.002697 * Math.cos(3 * g) + 0.00148 * Math.sin(3 * g)
  const ha = Math.acos(Math.cos(90.833 * RAD) / (Math.cos(lat * RAD) * Math.cos(decl)) - Math.tan(lat * RAD) * Math.tan(decl)) / RAD
  return { rise: 720 - 4 * (lon + ha) - eq, set: 720 - 4 * (lon - ha) - eq }
}

export function isAfterSunset(now: Date): boolean {
  const { rise, set } = sunTimesUtc(now)
  const m = now.getUTCHours() * 60 + now.getUTCMinutes()
  return m < rise || m >= set
}

export function resolveNight(mode: ThemeMode, dark: boolean): boolean {
  return mode === 'night' || (mode === 'auto' && dark)
}

function readMode(): ThemeMode {
  try {
    const v = typeof localStorage !== 'undefined' ? localStorage.getItem(KEY) : null
    return v === 'night' || v === 'auto' ? v : 'day'
  } catch {
    return 'day'
  }
}

let mode: ThemeMode = readMode()
let night = resolveNight(mode, isAfterSunset(new Date()))
const listeners = new Set<() => void>()

function update() {
  night = resolveNight(mode, isAfterSunset(new Date()))
  if (typeof document !== 'undefined') document.documentElement.dataset.theme = night ? 'night' : 'day'
  listeners.forEach((l) => l())
}
update()
// Check once a minute so «تلقائي» switches at sunset/sunrise while the app is open.
if (typeof window !== 'undefined') {
  window.setInterval(() => {
    if (mode === 'auto' && night !== isAfterSunset(new Date())) update()
  }, 60_000)
}

export const theme = {
  isNight: () => night,
  mode: () => mode,
  setMode(m: ThemeMode) {
    mode = m
    try {
      localStorage.setItem(KEY, m)
    } catch {
      // storage blocked: this session only
    }
    update()
  },
  setNight(v: boolean) {
    theme.setMode(v ? 'night' : 'day')
  },
  subscribe(l: () => void) {
    listeners.add(l)
    return () => {
      listeners.delete(l)
    }
  },
}

export function useNight(): boolean {
  return useSyncExternalStore(theme.subscribe, theme.isNight)
}

export function useThemeMode(): ThemeMode {
  return useSyncExternalStore(theme.subscribe, theme.mode)
}
