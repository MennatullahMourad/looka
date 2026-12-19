package com.looka.app.eye

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FaceDownTest {

    @Test
    fun pausesAfterThreeSecondsNearAndFaceDown() {
        val d = FaceDownDetector()
        assertFalse(d.onProximity(0, true))
        assertFalse(d.onAccelZ(0, -9.8f)) // down from t = 0
        assertFalse(d.onAccelZ(2_999, -9.7f))
        assertFalse(d.paused)
        assertTrue(d.onAccelZ(3_000, -9.8f)) // 3 s without a break -> changed
        assertTrue(d.paused)
        assertFalse(d.update(4_000)) // no second change
    }

    @Test
    fun resumesAtOnceWhenPickedUp() {
        val d = FaceDownDetector()
        d.onProximity(0, true); d.onAccelZ(0, -9.8f); d.onAccelZ(3_000, -9.8f)
        assertTrue(d.paused)
        assertTrue(d.onProximity(3_500, false)) // lifted off the table
        assertFalse(d.paused)
        // turned screen-up while the sensor still says near (e.g. a hand over it) also resumes
        d.onProximity(4_000, true); d.onAccelZ(4_000, -9.8f); d.onAccelZ(7_000, -9.8f)
        assertTrue(d.paused)
        assertTrue(d.onAccelZ(7_200, 9.8f))
        assertFalse(d.paused)
    }

    @Test
    fun aBreakInTheThreeSecondsStartsTheWaitAgain() {
        val d = FaceDownDetector()
        d.onProximity(0, true); d.onAccelZ(0, -9.8f)
        d.onAccelZ(2_000, -2.0f) // tilted up for a moment
        d.onAccelZ(2_500, -9.8f)
        assertFalse(d.onAccelZ(5_000, -9.8f)) // only 2.5 s since it went down again
        assertTrue(d.onAccelZ(5_500, -9.8f))
    }

    @Test
    fun slightTiltDoesNotFlicker() {
        val d = FaceDownDetector()
        d.onProximity(0, true); d.onAccelZ(0, -9.8f); d.onAccelZ(3_000, -9.8f)
        assertFalse(d.onAccelZ(3_500, -5.0f)) // between DOWN_Z (-7) and UP_Z (-4): stays paused
        assertTrue(d.paused)
    }

    @Test
    fun needsBothSensors() {
        val accOnly = FaceDownDetector()
        accOnly.onAccelZ(0, -9.8f)
        assertFalse(accOnly.onAccelZ(10_000, -9.8f)) // no proximity reading: never pauses (child lying on their back)
        val nearOnly = FaceDownDetector()
        nearOnly.onProximity(0, true)
        assertFalse(nearOnly.update(10_000)) // near (pocket, hand) but no face-down gravity: never pauses
        val faceUp = FaceDownDetector()
        faceUp.onProximity(0, true); faceUp.onAccelZ(0, 9.8f)
        assertFalse(faceUp.onAccelZ(10_000, 9.8f))
    }
}
