import { Navigate, Route, Routes } from 'react-router-dom'
import { REST_ALERT_PATHS } from './eye/alertRouting.ts'
import AdventureMap from './screens/AdventureMap.tsx'
import { ParentGate } from './components/ParentGate.tsx'
import CalibrationSetup from './screens/CalibrationSetup.tsx' // /calibrate; Calibration.tsx owner: Shaimaa
import Credits from './screens/Credits.tsx'
import DevEye from './screens/DevEye.tsx'
import Home from './screens/Home.tsx'
import Library from './screens/Library.tsx'
import Lock from './screens/Lock.tsx'
import More from './screens/More.tsx'
import ParentDashboard from './screens/ParentDashboard.tsx'
import ParentReports from './screens/ParentReports.tsx'
import ParentSettings from './screens/ParentSettings.tsx'
import ParentLink from './screens/ParentLink.tsx'
import ParentRemote from './screens/ParentRemote.tsx'
import Reader from './screens/Reader.tsx' // owner: Shaimaa
import RestAlert from './screens/RestAlert.tsx'
import Reward from './screens/Reward.tsx'
import Setup from './screens/Setup.tsx'
import TooCloseAlert from './screens/TooCloseAlert.tsx'
import Transition from './screens/Transition.tsx'
import Welcome, { Onboarding } from './screens/Welcome.tsx'
import AudioOnly from './screens/AudioOnly.tsx'
import AudioPicker from './screens/AudioPicker.tsx'
import LongBreakAlert from './screens/LongBreakAlert.tsx'
import Privacy from './screens/Privacy.tsx'
import BreakAlert from './screens/BreakAlert.tsx'
import Lab from './screens/Lab.tsx'
import PlayLearn from './screens/PlayLearn.tsx'

// One file per screen (src/screens), so two people rarely touch the same file.
export function AppRoutes() {
  return (
    <Routes>
      <Route path="/" element={<Welcome />} />
      <Route path="/welcome" element={<Onboarding />} />
      <Route path="/setup" element={<Setup />} />
      <Route path="/audio" element={<AudioPicker />} />
      <Route path="/audio/:storyId" element={<AudioOnly />} />
      <Route path="/play" element={<PlayLearn />} />
      <Route path="/home" element={<Home />} />
      <Route path="/library" element={<Library />} />
      <Route path="/reader/:storyId" element={<Reader />} />
      <Route path="/map" element={<AdventureMap />} />
      <Route path="/more" element={<More />} />
      <Route path="/reward" element={<Reward />} />
      <Route path="/alert/too-close" element={<TooCloseAlert />} />
      <Route path="/alert/break" element={<BreakAlert />} />
      <Route path="/alert/long-break" element={<LongBreakAlert />} />
      <Route path={REST_ALERT_PATHS.low_blink} element={<RestAlert kind="low_blink" />} />
      <Route path={REST_ALERT_PATHS.long_stare} element={<RestAlert kind="long_stare" />} />
      <Route path={REST_ALERT_PATHS.eyes_tired} element={<RestAlert kind="eyes_tired" />} />
      <Route path="/transition" element={<Transition />} />
      <Route path="/lock" element={<Lock />} />
      <Route path="/lab" element={<ParentGate><Lab /></ParentGate>} />
      <Route path="/calibrate" element={<ParentGate><CalibrationSetup /></ParentGate>} />
      <Route path="/credits" element={<Credits />} />
      <Route path="/privacy" element={<Privacy />} />

      {/* parent mode on the child's phone: behind the parent PIN */}
      <Route path="/parent" element={<ParentGate><ParentDashboard /></ParentGate>} />
      <Route path="/parent/reports" element={<ParentGate><ParentReports /></ParentGate>} />
      <Route path="/parent/settings" element={<ParentGate><ParentSettings /></ParentGate>} />

      {/* a PARENT's own phone (Safari on the iPhone in the demo), linked with a 6-digit code: no PIN gate */}
      <Route path="/parent/link" element={<ParentLink />} />
      <Route path="/parent/remote" element={<ParentRemote />} />

      {import.meta.env.DEV && <Route path="/dev/eye" element={<DevEye />} />}

      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
