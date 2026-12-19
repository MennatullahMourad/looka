// Parent page (on the child's phone): what LOOKA is sure of right now, the first-use calibration prompt
// (CONTRACT §5.2: repeats until calibrate() succeeds), and today's alert receipts (reason + evidence).
import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { CONFIDENCE_PARENT, confidenceOf, isCalibrated, receiptsStore, receiptText, useCalibrated, useReceipts, type Confidence } from '../eye/confidence.ts'
import { useEyeState } from '../eye/useEye.ts'
import { Button, Card } from './ui.tsx'

const DOT: Record<Confidence, string> = {
  confident: '#22a99f',
  not_sure: '#8b6be0',
  not_visible: '#e59a3c',
  monitoring_blocked: '#9aa6bf',
}

function hhmm(t: number): string {
  const d = new Date(t)
  const h = d.getHours()
  return `${h % 12 === 0 ? 12 : h % 12}:${String(d.getMinutes()).padStart(2, '0')} ${h < 12 ? 'ص' : 'م'}`
}

export function ConfidenceCard() {
  const state = useEyeState()
  const webCal = useCalibrated()
  const navigate = useNavigate()
  const conf = confidenceOf(state, webCal)
  const calibrated = isCalibrated(state, webCal)
  const words = CONFIDENCE_PARENT[conf]
  return (
    <Card style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <span aria-hidden style={{ width: 12, height: 12, borderRadius: '50%', background: DOT[conf], boxShadow: `0 0 0 4px ${DOT[conf]}33` }} />
        <h2 style={{ flex: 1, fontSize: 18, color: 'var(--text)' }}>لوكا دلوقتي: {words.title}</h2>
      </div>
      <p className="small muted" style={{ lineHeight: 1.6 }}>{words.why}</p>
      {(state?.baselineState === 'LEARNING' || state?.baselineState === 'PROVISIONAL') && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, padding: '8px 12px', borderRadius: 12, background: 'var(--purple-soft)' }}>
          <span style={{ fontSize: 16 }}>👁️</span>
          <p className="small" style={{ color: 'var(--purple-text)' }}>
            {state.baselineState === 'LEARNING'
              ? 'لوكا بتتعلّم عيون طفلك — لسّه بجمع دقايق كافية.'
              : 'لوكا لسّه بتتعلّم — التنبيهات محتاطة لحد ما يتأكد النمط.'}
          </p>
        </div>
      )}
      {!calibrated && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 8, padding: 12, borderRadius: 16, background: 'var(--purple-soft)' }}>
          <p style={{ fontWeight: 700, color: 'var(--purple-text)' }}>عايروا المسافة لطفلكم: دقيقة واحدة بمسطرة، والمسافة تبقى أدق.</p>
          <Button variant="purple" onClick={() => navigate('/calibrate')}>
            يلا نعاير
          </Button>
        </div>
      )}
    </Card>
  )
}

export function ReceiptsCard() {
  useReceipts() // re-render on a new receipt
  const [all, setAll] = useState(false)
  const today = receiptsStore.today()
  const shown = all ? today : today.slice(0, 4)
  return (
    <Card style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
      <h2 style={{ fontSize: 18, color: 'var(--text)' }}>تنبيهات النهارده وسببها</h2>
      {today.length === 0 ? (
        <p className="small muted">مفيش تنبيهات النهارده.</p>
      ) : (
        <ul style={{ listStyle: 'none', margin: 0, padding: 0, display: 'flex', flexDirection: 'column', gap: 6 }}>
          {shown.map((r) => {
            const { title, evidence } = receiptText(r)
            return (
              <li key={`${r.t}-${r.type}`} style={{ display: 'flex', gap: 10, alignItems: 'baseline', paddingBlock: 6, borderBottom: '1px solid var(--border)' }}>
                <span className="small muted num" style={{ flex: 'none', minWidth: 58 }}>{hhmm(r.t)}</span>
                <span style={{ flex: 1 }}>
                  <span style={{ fontWeight: 800 }}>{title}</span>
                  {evidence && <span className="small muted" style={{ display: 'block' }}>{evidence}</span>}
                </span>
                <span aria-label={CONFIDENCE_PARENT[r.confidence].title} title={CONFIDENCE_PARENT[r.confidence].title} style={{ flex: 'none', width: 9, height: 9, borderRadius: '50%', background: DOT[r.confidence] }} />
              </li>
            )
          })}
        </ul>
      )}
      {today.length > 4 && (
        <button type="button" className="small" onClick={() => setAll((a) => !a)} style={{ alignSelf: 'flex-start', background: 'none', border: 0, color: 'var(--blue-title)', fontFamily: 'inherit', fontWeight: 700, cursor: 'pointer', padding: 4 }}>
          {all ? 'أقل' : `كل التنبيهات (${today.length})`}
        </button>
      )}
    </Card>
  )
}

