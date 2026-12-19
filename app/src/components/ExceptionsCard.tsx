// Parent settings (behind the PIN): LOOKA watches every app; the parent picks the apps where it stays
// quiet (architecture v2, 2026-11-28: "monitor all, parents choose exceptions only"). The Android part
// (UsageStatsManager, setExceptions / getInstalledApps, CONTRACT §5.14) is built in Kotlin;
// this card works with either return shape and keeps the list on this phone too.
import { useMemo, useState } from 'react'
import { eye, mockEye } from '../eye/client.ts'
import { DEMO_APPS, EXCEPTIONS_KEY, normalizeApps, readExceptions, type ExceptionsApi, type InstalledApp } from '../lib/exceptions.ts'
import { Button, Card, Chip } from './ui.tsx'

export function ExceptionsCard() {
  const api = eye as unknown as ExceptionsApi
  const supported = typeof api.getInstalledApps === 'function' || mockEye !== null
  const [apps, setApps] = useState<InstalledApp[] | null>(null)
  const [chosen, setChosen] = useState<Set<string>>(() => new Set(readExceptions()))
  const [open, setOpen] = useState(false)
  const [query, setQuery] = useState('')
  const [saved, setSaved] = useState('')

  function openList() {
    setOpen(true)
    if (apps !== null) return
    if (typeof api.getInstalledApps === 'function') {
      api.getInstalledApps().then((r) => setApps(normalizeApps(r)), () => setApps([]))
    } else {
      setApps(DEMO_APPS)
    }
  }

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase()
    return (apps ?? []).filter((a) => !q || a.label.toLowerCase().includes(q))
  }, [apps, query])

  const names = (apps ?? DEMO_APPS).filter((a) => chosen.has(a.package)).map((a) => a.label)

  async function save() {
    const packages = [...chosen]
    try {
      localStorage.setItem(EXCEPTIONS_KEY, JSON.stringify(packages))
    } catch {
      // storage blocked: the plugin still gets the list
    }
    try {
      await api.setExceptions?.({ packages })
      setSaved('اتحفظت')
    } catch {
      setSaved('ما اتحفظتش، جرّبوا تاني')
    }
    setOpen(false)
  }

  if (!supported) return null
  return (
    <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <h2 style={{ fontSize: 18, color: 'var(--text)' }}>تطبيقات لوكا متشتغلش فيها</h2>
      <p className="small muted" style={{ lineHeight: 1.6 }}>
        لوكا بتراقب كل التطبيقات. اختاروا بس التطبيقات اللي لوكا متشتغلش فيها، زي حصة أونلاين.
      </p>
      {!open && (
        <>
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            {names.length === 0 ? <span className="small muted">مفيش استثناءات.</span> : names.map((n) => <Chip key={n}>{n}</Chip>)}
          </div>
          <Button variant="outline" onClick={openList}>
            اختاروا التطبيقات
          </Button>
          {saved && <p className="small" role="status" style={{ color: 'var(--teal-text)', fontWeight: 700 }}>{saved}</p>}
        </>
      )}
      {open && (
        <>
          {mockEye !== null && <Chip tone="purple">تطبيقات تجريبية</Chip>}
          <label className="field">
            <input type="search" placeholder="دوّروا على تطبيق" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="دوّروا على تطبيق" />
          </label>
          {apps === null ? (
            <p className="small muted">بنجيب التطبيقات…</p>
          ) : (
            <ul style={{ listStyle: 'none', margin: 0, padding: 0, maxHeight: 300, overflowY: 'auto', display: 'flex', flexDirection: 'column' }}>
              {shown.map((a) => (
                <li key={a.package}>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 10, minHeight: 44, borderBottom: '1px solid var(--border)', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={chosen.has(a.package)}
                      onChange={(e) =>
                        setChosen((c) => {
                          const n = new Set(c)
                          if (e.target.checked) n.add(a.package)
                          else n.delete(a.package)
                          return n
                        })
                      }
                      style={{ width: 20, height: 20 }}
                    />
                    <span style={{ fontWeight: 700 }}>{a.label}</span>
                  </label>
                </li>
              ))}
            </ul>
          )}
          <div style={{ display: 'flex', gap: 8 }}>
            <Button onClick={() => void save()} style={{ flex: 1 }}>
              حفظ
            </Button>
            <Button variant="outline" onClick={() => { setChosen(new Set(readExceptions())); setOpen(false) }} style={{ flex: 1 }}>
              إلغاء
            </Button>
          </div>
        </>
      )}
    </Card>
  )
}
