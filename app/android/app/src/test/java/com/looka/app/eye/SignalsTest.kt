package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SignalsTest {

    // --- BlendshapeBlinkDetector ---

    @Test
    fun blinkCountedOnReopenWithHysteresis() {
        // default rule from rate15-002: close at mean >= 0.30, open again below 0.18
        val d = BlendshapeBlinkDetector()
        assertFalse(d.update(0, 0.1f, 0.1f))
        assertFalse(d.update(33, 0.29f, 0.29f)) // just under 0.30: stays open
        assertFalse(d.eyesClosed)
        assertFalse(d.update(66, 0.35f, 0.25f)) // mean 0.30 -> closes
        assertTrue(d.eyesClosed)
        assertFalse(d.update(133, 0.2f, 0.2f)) // between 0.18 and 0.30: still closed
        assertFalse(d.update(166, 0.18f, 0.18f)) // == open threshold: still closed
        assertTrue(d.update(200, 0.1f, 0.1f)) // below 0.18 -> reopens -> one blink (1-frame runs count)
        assertFalse(d.update(266, 0.1f, 0.1f))
    }

    @Test
    fun oneClosedFrameIsEnoughForTheDefaultRule() {
        val d = BlendshapeBlinkDetector()
        assertFalse(d.update(0, 0.5f, 0.5f))
        assertTrue(d.update(66, 0.0f, 0.0f)) // min closed run 1 frame
    }

    @Test
    fun longClosureIsNotABlink() {
        val d = BlendshapeBlinkDetector()
        d.update(0, 0.9f, 0.9f)
        assertFalse(d.update(1500, 0.0f, 0.0f))
    }

    @Test
    fun resetForgetsHalfSeenBlink() {
        val d = BlendshapeBlinkDetector()
        d.update(0, 0.9f, 0.9f)
        d.reset()
        assertFalse(d.update(100, 0.0f, 0.0f))
    }

    // --- QualityGuard ---

    @Test
    fun qualityRuleOrder() {
        assertEquals("dark", QualityGuard.check(10.0, false, 80.0).reason) // dark first
        assertEquals("no_face", QualityGuard.check(120.0, false, null).reason)
        assertEquals("head_angle", QualityGuard.check(120.0, true, 45.0).reason)
        assertTrue(QualityGuard.check(120.0, true, 10.0).reliable)
    }

    @Test
    fun headAngleFromMatrix() {
        val identity = floatArrayOf(1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, -40f, 1f)
        assertEquals(0.0, QualityGuard.headAngleDeg(identity)!!, 1e-6)
        // 40 degrees yaw (rotation about y), scaled by 2: angle must not depend on the scale
        val c = Math.cos(Math.toRadians(40.0)).toFloat() * 2
        val s = Math.sin(Math.toRadians(40.0)).toFloat() * 2
        val yaw = floatArrayOf(c, 0f, -s, 0f, 0f, 2f, 0f, 0f, s, 0f, c, 0f, 0f, 0f, -40f, 1f)
        assertEquals(40.0, QualityGuard.headAngleDeg(yaw)!!, 1e-4)
    }

    // --- Distance ---

    /** Two irises, each a square of side `px` (in a 100x100 image) around the centre. */
    private fun irisLandmarks(px: Float): FloatArray {
        val h = px / 2 / 100f
        fun eye(cx: Float) = floatArrayOf(cx, 0.5f, cx + h, 0.5f, cx, 0.5f - h, cx - h, 0.5f, cx, 0.5f + h)
        return eye(0.3f) + eye(0.7f)
    }

    @Test
    fun irisPxAndPinhole() {
        val iris = Distance.irisPx(irisLandmarks(20f), 100, 100)!!
        assertEquals(20.0, iris, 1e-4)
        assertNull(Distance.irisPx(irisLandmarks(5f), 100, 100)) // below MIN_IRIS_PX
        assertEquals(500.0 * 1.17 / 20.0, Distance.fromFocal(500.0, iris), 1e-4) // landmarks are floats
    }

    @Test
    fun calibrationScaleIsMedianTimesDistance() {
        val scale = Distance.scaleFrom(30.0, listOf(19.0, 20.0, 50.0))
        assertEquals(600.0, scale, 1e-9)
        assertEquals(30.0, Distance.fromScale(scale, 20.0), 1e-9)
        assertEquals(20.0, Distance.fromScale(scale, 30.0), 1e-9)
    }

    // --- EyeSignals ---

    private fun frame(ms: Long, face: Boolean = true, brightness: Double = 120.0, iris: Double? = 20.0, blink: Float = 0f) =
        EyeSignals.Frame(ms, brightness, face, 5.0, iris, blink, blink)

    /** Feeds `seconds` seconds at 15 fps; `blinkEverySec` > 0 puts one short blink in those seconds. */
    private fun feed(s: EyeSignals, fromSec: Int, seconds: Int, blinkEverySec: Int = 0, face: Boolean = true, brightness: Double = 120.0): EyeState {
        var last: EyeState? = null
        for (sec in fromSec until fromSec + seconds) {
            for (i in 0 until 15) {
                val ms = sec * 1000L + i * 66
                val closed = blinkEverySec > 0 && sec % blinkEverySec == 0 && i in 3..4
                s.onFrame(frame(ms, face, brightness, blink = if (closed) 0.9f else 0f))
            }
            last = s.tick(1_700_000_000_000L + sec * 1000L, (sec + 1) * 1000L)
        }
        return last!!
    }

    @Test
    fun noFaceIsUnreliableWithNullDistanceAndZeroStaring() {
        val s = EyeSignals().apply { focalPx = 500.0 }
        val st = feed(s, 0, 3, face = false)
        assertFalse(st.reliable)
        assertEquals("no_face", st.reason)
        assertNull(st.distanceCm)
        assertEquals(0, st.staringSec)
    }

    @Test
    fun darkFramesGiveDarkReasonAndLighting() {
        val st = feed(EyeSignals(), 0, 2, brightness = 10.0)
        assertEquals("dark", st.reason)
        assertEquals("dark", st.lighting)
    }

    @Test
    fun distanceUsesCalibrationWhenPresent() {
        val s = EyeSignals().apply { focalPx = 500.0 }
        assertEquals(29.3, feed(s, 0, 1).distanceCm!!, 1e-9) // 500 * 1.17 / 20 = 29.25 -> 29.3
        s.irisScalePxCm = 800.0
        assertEquals(40.0, feed(s, 1, 1).distanceCm!!, 1e-9)
    }

    @Test
    fun confidenceAndDistanceCalibratedFollowContract51() {
        val s = EyeSignals().apply { focalPx = 500.0 }
        // reliable, adult 1.17 cm iris (§5.2) -> not_sure, not calibrated
        feed(s, 0, 1).let { assertEquals("not_sure", it.confidence); assertFalse(it.distanceCalibrated) }
        // not reliable -> not_visible, whatever the calibration
        feed(s, 1, 1, face = false).let { assertEquals("not_visible", it.confidence); assertFalse(it.distanceCalibrated) }
        s.irisScalePxCm = 800.0
        feed(s, 2, 1, face = false).let { assertEquals("not_visible", it.confidence); assertTrue(it.distanceCalibrated) }
        // reliable + the child's own iris scale -> confident
        feed(s, 3, 1).let { assertEquals("confident", it.confidence); assertTrue(it.distanceCalibrated) }
    }

    @Test
    fun confidenceOfSameOrderAsTheWeb() {
        assertEquals("monitoring_blocked", confidenceOf(running = false, reliable = true, distanceCalibrated = true))
        assertEquals("not_visible", confidenceOf(running = true, reliable = false, distanceCalibrated = true))
        assertEquals("not_sure", confidenceOf(running = true, reliable = true, distanceCalibrated = false))
        assertEquals("confident", confidenceOf(running = true, reliable = true, distanceCalibrated = true))
    }

    @Test
    fun blinkRateBaselineAndStaring() {
        val s = EyeSignals()
        // 1 blink every 4 s for the first 60 reliable seconds -> 15 blinks -> baseline 15/min
        val st = feed(s, 0, 60, blinkEverySec = 4)
        assertEquals(15.0, st.blinkBaselinePerMin!!, 1e-9)
        assertEquals(15.0, st.blinkRatePerMin!!, 1e-9)
        // then no blinks for 25 s: staring grows, the rolling rate drops, the baseline stays
        val later = feed(s, 60, 25)
        assertTrue(later.staringSec >= 24)
        assertEquals(15.0, later.blinkBaselinePerMin!!, 1e-9)
        assertTrue(later.blinkRatePerMin!! < 15.0)
    }

    /** `seconds` seconds at `fps` frames per second, close face (distance 25 cm with focalPx 500 / iris 23.4 px). */
    private fun feedAt(s: EyeSignals, fromSec: Int, seconds: Int, fps: Int, blinkEverySec: Int = 4): List<EyeState> =
        (fromSec until fromSec + seconds).map { sec ->
            for (i in 0 until fps) {
                val ms = sec * 1000L + i * (1000L / fps)
                val closed = sec % blinkEverySec == 0 && i == 1
                s.onFrame(EyeSignals.Frame(ms, 120.0, true, 5.0, 23.4, if (closed) 0.9f else 0f, if (closed) 0.9f else 0f))
            }
            s.tick(1_700_000_000_000L + sec * 1000L, (sec + 1) * 1000L)
        }

    @Test
    fun belowTenFpsTheBlinkRateIsNotSureButDistanceStays() {
        val s = EyeSignals().apply { focalPx = 500.0 }
        val e = DecisionEngine()
        val states = feedAt(s, 0, 90, fps = 8, blinkEverySec = 30) // very few blinks: would be low_blink at 15 fps
        val events = states.mapIndexed { i, st -> e.decide(st, 1.0, (i + 1).toDouble()) }.flatten()
        assertEquals(8.0, s.analysisFps, 0.01)
        assertTrue(states.all { it.blinkRatePerMin == null })
        assertTrue(states.all { it.blinkBaselinePerMin == null }) // no baseline from a low-fps minute
        assertTrue(states.all { it.reliable && it.distanceCm != null })
        assertTrue(events.none { it.type == "low_blink" || it.type == "eyes_tired" })
        assertTrue(events.any { it.type == "too_close" }) // 500 * 1.17 / 23.4 = 25 cm: distance alerts unchanged
    }

    @Test
    fun theBlinkRateComesBackWhenTheLast10sReach10Fps() {
        val s = EyeSignals()
        feedAt(s, 0, 70, fps = 9)
        assertEquals(null, feedAt(s, 70, 1, fps = 9).last().blinkRatePerMin)
        // 10 s at 15 fps: the 10 s window is back above 10 fps
        val back = feedAt(s, 71, 10, fps = 15)
        assertTrue(s.analysisFps >= EyeSignals.MIN_BLINK_FPS)
        assertTrue(back.last().blinkRatePerMin != null)
        assertTrue(back.last().blinkBaselinePerMin != null) // set at the first second with enough fps
        // exactly 10 fps is enough
        val s10 = EyeSignals()
        assertTrue(feedAt(s10, 0, 20, fps = 10).last().blinkRatePerMin != null)
    }

    @Test
    fun resetBlinkWindowAfterEyesTiredStartsTheRatesFromEmpty() {
        val s = EyeSignals()
        val before = feed(s, 0, 120, blinkEverySec = 4)
        assertTrue(before.blinkRatePerMin != null)
        assertTrue(s.blinkRateWindowPerMin != null)
        s.resetBlinkWindow()
        assertEquals(null, s.blinkRateWindowPerMin)
        // 60 s rate needs 10 reliable seconds again, the 5 min rate 60
        assertEquals(null, feed(s, 120, 5, blinkEverySec = 4).blinkRatePerMin)
        val back = feed(s, 125, 10, blinkEverySec = 4)
        assertTrue(back.blinkRatePerMin != null)
        assertEquals(null, s.blinkRateWindowPerMin)
        assertTrue(back.blinkBaselinePerMin != null) // the session baseline stays
    }

    @Test
    fun noBaselineOrRateTooEarly() {
        val st = feed(EyeSignals(), 0, 5, blinkEverySec = 2)
        assertNull(st.blinkBaselinePerMin)
        assertNull(st.blinkRatePerMin) // fewer than 10 reliable seconds
    }
}
