// Wrapper shown after first-time setup. Renders Calibration with a "لاحقاً" button that lets
// the parent skip for now. The app still works with the average-iris fallback distance; the
// calibration prompt in ConfidenceCards repeats until calibration succeeds (CONTRACT §5.2).
import { useNavigate, useSearchParams } from 'react-router-dom'
import Calibration from './Calibration.tsx'

export default function CalibrationSetup() {
  const [params] = useSearchParams()
  const navigate = useNavigate()
  const fromSetup = params.get('from') === 'setup'

  return (
    <>
      <Calibration />
      {fromSetup && (
        <button
          type="button"
          style={{
            position: 'fixed',
            top: 16,
            insetInlineEnd: 16,
            background: 'none',
            border: 'none',
            fontFamily: 'inherit',
            fontWeight: 700,
            fontSize: 15,
            color: 'var(--blue-title)',
            cursor: 'pointer',
            padding: '6px 10px',
            zIndex: 1000,
          }}
          onClick={() => navigate('/home', { replace: true })}
        >
          لاحقاً
        </button>
      )}
    </>
  )
}
