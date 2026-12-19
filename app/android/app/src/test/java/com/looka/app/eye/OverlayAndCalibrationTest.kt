package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OverlayAndCalibrationTest {

    // --- OverlayState ---

    @Test
    fun tooCloseCornerIsNonBlockingAndGivesWayToTheFullScreen() {
        val s = OverlayState()
        assertTrue(s.showCorner(0))
        assertTrue(s.cornerVisible(1_000, appInForeground = false))
        assertFalse(s.cornerVisible(1_000, appInForeground = true)) // LOOKA in front: the web shows its own
        assertNull(s.visible(false).alert) // the corner is not a full-screen alert
        // still too close: the full screen replaces Looka in the corner
        assertTrue(s.showAlert("too_close", 9_000))
        assertFalse(s.cornerVisible(9_000, false))
        assertNull(s.cornerUntilMs)
        // moved back in time: the corner goes, nothing else
        val t = OverlayState()
        t.showCorner(0)
        t.hideCorner()
        assertFalse(t.cornerVisible(1_000, false))
        // never stays forever
        val u = OverlayState()
        u.showCorner(0)
        assertFalse(u.cornerVisible(OverlayState.CORNER_MAX_MS, false))
        // not under the lock or an open full-screen alert; the lock removes it
        val v = OverlayState()
        v.lock("sleep", 0)
        assertFalse(v.showCorner(0))
        val w = OverlayState()
        w.showCorner(0)
        w.lock("study", 1_000)
        assertNull(w.cornerUntilMs)
    }

    @Test
    fun alertCountsDownAndClosesOnlyAfterTheTimer() {
        val s = OverlayState()
        assertTrue(s.showAlert("long_stare", 0))
        assertEquals(20, s.alertSecondsLeft(0))
        assertFalse(s.dismissAlert(19_000))
        assertEquals(1, s.alertSecondsLeft(19_000))
        assertTrue(s.dismissAlert(20_000))
        assertNull(s.alert)
    }

    @Test
    fun tooCloseHasNoTimerAndClosesWhenTheChildMovesBack() { // T5
        val s = OverlayState()
        assertTrue(s.showAlert("too_close", 0))
        assertEquals(0, s.alertSecondsLeft(0))
        assertTrue(s.closeTooClose())
        assertNull(s.alert)
        assertTrue(s.showAlert("too_close", 1000))
        assertTrue(s.showAlert("break", 2000)) // the break replaces it
        assertEquals("break", s.alert!!.kind)
        assertFalse(s.closeTooClose())
    }

    @Test
    fun oneAlertAtATimeButEyesTiredReplacesAMilderOne() {
        val s = OverlayState()
        assertTrue(s.showAlert("low_blink", 0))
        assertFalse(s.showAlert("long_stare", 1000))
        assertTrue(s.showAlert("eyes_tired", 2000))
        assertEquals("eyes_tired", s.alert!!.kind)
        assertEquals(60, s.alertSecondsLeft(2000))
        assertFalse(s.showAlert("eyes_tired", 3000)) // no restart of the same alert
        assertFalse(s.showAlert("unknown_kind", 3000))
    }

    @Test
    fun nothingIsDrawnWhileLookaIsInTheForeground() {
        val s = OverlayState()
        s.showAlert("too_close", 0)
        s.setDim(0.4)
        assertEquals(OverlayState.Layers(0.0, null, null), s.visible(appInForeground = true))
        val bg = s.visible(appInForeground = false)
        assertEquals(0.4, bg.dimLevel, 0.0)
        assertEquals("too_close", bg.alert!!.kind)
    }

    @Test
    fun dimLevelIsClampedAndTinyLevelsRemoveTheLayer() {
        val s = OverlayState()
        s.setDim(1.7); assertEquals(1.0, s.dimLevel, 0.0)
        s.setDim(0.004); assertEquals(0.0, s.dimLevel, 0.0)
        s.setDim(-1.0); assertEquals(0.0, s.dimLevel, 0.0)
    }

    @Test
    fun lockHidesAlertsGoesBreakThenPinAndUnlockClearsEverything() {
        val s = OverlayState()
        s.showAlert("low_blink", 0)
        s.setDim(0.6)
        s.lock("sleep", 1000)
        assertNull(s.alert)
        assertFalse(s.showAlert("too_close", 2000)) // no alerts while locked
        s.lock("study", 5000) // a second lock call keeps the running break
        assertEquals("sleep", s.lock!!.reason)
        assertEquals(120, s.breakSecondsLeft(1000))
        assertFalse(s.finishBreak(120_000)) // 119 s after the start
        assertTrue(s.finishBreak(121_000))
        assertTrue(s.lock!!.breakDone)
        s.unlock()
        assertNull(s.lock)
        assertEquals(0.0, s.dimLevel, 0.0)
        assertEquals(OverlayState.Layers(0.0, null, null), s.visible(appInForeground = false))
    }

    @Test
    fun lowBlinkBannerShowsForFiveSecondsOnlyInTheBackgroundAndNotUnderTheLock() {
        val s = OverlayState()
        assertTrue(s.showBanner(1_000))
        assertNull(s.alert) // a banner, never the full-screen alert
        assertTrue(s.bannerVisible(1_000, appInForeground = false))
        assertTrue(s.bannerVisible(5_999, appInForeground = false))
        assertFalse(s.bannerVisible(6_000, appInForeground = false)) // gone by itself after 5 s
        assertFalse(s.bannerVisible(2_000, appInForeground = true)) // the web shows its own
        s.showBanner(10_000)
        s.clearAlert() // LOOKA came to the front
        assertFalse(s.bannerVisible(10_500, appInForeground = false))
        s.lock("study", 20_000)
        assertFalse(s.showBanner(20_500))
        assertFalse(s.bannerVisible(20_600, appInForeground = false))
    }

    @Test
    fun lockStateForGetLockState() {
        val s = OverlayState()
        assertFalse(s.isLocked)
        s.lock("study", 0)
        assertTrue(s.isLocked)
        s.finishBreak(121_000) // PIN step: still locked
        assertTrue(s.isLocked)
        s.unlock()
        assertFalse(s.isLocked)
        // locked even while LOOKA is in the foreground (nothing drawn then)
        s.lock("sleep", 0)
        assertNull(s.visible(appInForeground = true).lock)
        assertTrue(s.isLocked)
    }

    // --- focal length -> px ---

    @Test
    fun focalPxScalesFocalMmToTheImageLongSide() {
        // 4 mm lens, 6.4 x 4.8 mm sensor, 640 x 480 image -> 4 / 6.4 * 640 = 400 px
        assertEquals(400.0, Distance.focalPx(4.0, 6.4, 4.8, 640, 480)!!, 1e-9)
        // rotated (portrait) image: same long side
        assertEquals(400.0, Distance.focalPx(4.0, 6.4, 4.8, 480, 640)!!, 1e-9)
        assertNull(Distance.focalPx(0.0, 6.4, 4.8, 640, 480))
        assertNull(Distance.focalPx(4.0, 6.4, 4.8, 0, 0))
    }

    // --- calibration ---

    @Test
    fun calibrationNeedsEnoughFramesAndGivesMedianTimesDistance() {
        val c = Calibration(40.0)
        repeat(29) { assertFalse(c.add(20.0)) }
        assertTrue(c.add(30.0)) // 30th frame
        val ok = c.finish(timedOut = false) as Calibration.Outcome.Ok
        assertEquals(800.0, ok.scalePxCm, 1e-9) // median 20 px * 40 cm
        assertEquals(30, ok.samples)
        assertEquals(40.0, Distance.fromScale(ok.scalePxCm, 20.0), 1e-9)
    }

    @Test
    fun calibrationFailsWithFewFrames() {
        val c = Calibration(30.0)
        repeat(14) { c.add(20.0) }
        assertEquals(Calibration.Outcome.Failed("timeout"), c.finish(timedOut = true))
        assertEquals(Calibration.Outcome.Failed("not_enough_samples"), c.finish(timedOut = false))
        c.add(20.0) // 15 frames is enough on timeout
        assertTrue(c.finish(timedOut = true) is Calibration.Outcome.Ok)
    }

    @Test
    fun calibrationNotReliableWhenNoReliableFrameCameEarly() {
        val c = Calibration(40.0)
        assertEquals(5_000L, Calibration.NOT_RELIABLE_MS)
        assertEquals(Calibration.Outcome.Failed("not_reliable"), c.checkNotReliable()) // nothing in the first 5 s
        c.add(20.0)
        assertNull(c.checkNotReliable()) // one reliable frame: keep collecting until 30 frames or the timeout
    }

    @Test
    fun calibrationDistanceRange() {
        assertTrue(Calibration.validDistance(20.0))
        assertTrue(Calibration.validDistance(60.0))
        assertFalse(Calibration.validDistance(19.9))
        assertFalse(Calibration.validDistance(null))
    }
}
