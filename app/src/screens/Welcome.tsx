// Design board, first two screens:
//   "/"        splash: the LOOKA logo, «لوكا», the tagline, a balloon and Looka on her rock.
//              Tap (or wait 2.5 s) to go on.
//   "/welcome" onboarding: Looka with open wings, page dots, «أهلاً بيك في لوكا!», "يلا نبدأ".
// A phone that is already set up goes straight from the splash to home.
import { useEffect } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Icon } from '../components/icons.tsx'
import { Logo } from '../components/Logo.tsx'
import { ScreenShell } from '../components/ScreenShell.tsx'
import { Icon3D, LinkButton, Mascot } from '../components/ui.tsx'
import { privacy } from '../lib/privacy.ts'
import { useProfile } from '../lib/profile.ts'
import { useLinkRole } from '../services/link.ts'

export default function Welcome() {
  const navigate = useNavigate()
  const { setupDone } = useProfile()
  const parentPhone = useLinkRole()?.role === 'parent'
  const next = parentPhone ? '/parent/remote' : setupDone ? '/home' : '/welcome'
  useEffect(() => {
    const id = setTimeout(() => navigate(next, { replace: true }), 2500)
    return () => clearTimeout(id)
  }, [navigate, next])

  return (
    <ScreenShell nav="none">
      <button
        type="button"
        onClick={() => navigate(next, { replace: true })}
        aria-label="يلا نبدأ"
        style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 6, paddingTop: 30, border: 0, background: 'none', cursor: 'pointer' }}
      >
        <Logo width={290} />
        <div style={{ position: 'relative', width: '100%', display: 'flex', justifyContent: 'center', marginTop: 18 }}>
          <span style={{ position: 'absolute', insetInlineEnd: 8, top: 0 }}>
            <Icon3D name="balloon" size={70} />
          </span>
          <Mascot pose="island" size={300} alt="لوكا واقفة على جزيرتها" />
        </div>
      </button>
    </ScreenShell>
  )
}

export function Onboarding() {
  return (
    <ScreenShell nav="none">
      <div style={{ flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'flex-end', gap: 14, paddingBottom: 18 }}>
        <Mascot pose="stop" size={290} alt="لوكا فاتحة جناحاتها" />
        <div style={{ display: 'flex', gap: 8 }} aria-hidden="true">
          <span style={{ width: 9, height: 9, borderRadius: '50%', background: '#a9cdf0' }} />
          <span style={{ width: 9, height: 9, borderRadius: '50%', background: 'var(--yellow)' }} />
          <span style={{ width: 9, height: 9, borderRadius: '50%', background: '#a9cdf0' }} />
        </div>
        <div style={{ width: '100%', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 10, padding: '18px 8px 4px', borderRadius: 30, background: 'linear-gradient(180deg, rgba(255,255,255,0) 0%, rgba(255,255,255,0.85) 22%)' }}>
          <h1 style={{ fontSize: 28 }}>أهلاً بيك في لوكا!</h1>
          <p style={{ fontSize: 17, fontWeight: 600, color: 'var(--blue-title)', textAlign: 'center', lineHeight: 1.6 }}>
            يلا نخلّي وقت الشاشة أأمن وأذكى
            <br />
            وأحلى كمان!
          </p>
          <LinkButton to={privacy.accepted() ? '/setup' : '/privacy?next=/setup'} block style={{ marginTop: 8, minHeight: 56, fontSize: 20, justifyContent: 'space-between', padding: '0 28px' }}>
            <span style={{ flex: 1, textAlign: 'center' }}>يلا نبدأ</span>
            <Icon name="arrow" size={22} strokeWidth={2.4} />
          </LinkButton>
          {/* «عندي حساب بالفعل» removed (Menna 2026-11-28): there are no accounts, the child's data stays on
              this phone only (privacy), so the button promised something that does not exist */}
          <Link to="/parent/link" style={{ fontWeight: 700, fontSize: 16, marginTop: 4 }}>
            ده موبايل ولي الأمر
          </Link>
        </div>
      </div>
    </ScreenShell>
  )
}
