package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EyesClosedWatchTest {
    /** Frames every 66 ms (15 fps) from `fromMs` for `durMs`; returns the ms of every frame that fired. */
    private fun run(w: EyesClosedWatch, fromMs: Long, durMs: Long, reliable: Boolean = true, l: Float = 0.9f, r: Float = 0.9f) =
        (fromMs until fromMs + durMs step 66).filter { w.onFrame(it, reliable, l, r) }

    @Test
    fun threeSecondsClosedGiveOneEvent() {
        val w = EyesClosedWatch()
        val fired = run(w, 0, 6_000) // keeps the eyes shut for 6 s: still one event
        assertEquals(1, fired.size)
        assertTrue(fired[0] in 3_000..3_066)
    }

    @Test
    fun twoAndAHalfSecondsGiveNothing() {
        val w = EyesClosedWatch()
        assertTrue(run(w, 0, 2_500).isEmpty())
        assertFalse(w.onFrame(2_600, true, 0.0f, 0.0f)) // eyes open again
    }

    @Test
    fun qualityNotOkGivesNothingAndBreaksTheRun() {
        val w = EyesClosedWatch()
        assertTrue(run(w, 0, 5_000, reliable = false).isEmpty())
        // 2 s closed, one unreliable frame, 2 s closed again: never 3 s in a row
        val w2 = EyesClosedWatch()
        assertTrue(run(w2, 0, 2_000).isEmpty())
        assertFalse(w2.onFrame(2_000, false, 0.9f, 0.9f))
        assertTrue(run(w2, 2_066, 2_000).isEmpty())
    }

    @Test
    fun oneEyeClosedIsNotEnough() {
        // mean of the two scores: one eye at 0.5, the other open -> 0.25 < 0.30
        assertTrue(run(EyesClosedWatch(), 0, 5_000, l = 0.5f, r = 0.0f).isEmpty())
    }

    @Test
    fun cooldownTenSeconds() {
        val w = EyesClosedWatch()
        assertEquals(1, run(w, 0, 3_500).size) // fires at ~3 s
        w.onFrame(3_600, true, 0f, 0f) // open
        assertTrue(run(w, 3_700, 3_500).isEmpty()) // closed again 3.5 s, but < 10 s since the last event
        w.onFrame(7_300, true, 0f, 0f)
        assertEquals(1, run(w, 14_000, 3_500).size) // > 10 s later: fires again
    }

    @Test
    fun eyeSignalsHandsTheEventOverOnceWithoutTouchingTheBlinkCount() {
        val s = EyeSignals()
        for (t in 0L until 4_000L step 66) s.onFrame(EyeSignals.Frame(t, 120.0, true, 5.0, 20.0, 0.9f, 0.9f))
        assertTrue(s.takeEyesClosed())
        assertFalse(s.takeEyesClosed())
        s.onFrame(EyeSignals.Frame(4_100, 120.0, true, 5.0, 20.0, 0f, 0f))
        assertEquals(0, s.blinksTotal) // a 4 s closure is not a blink
    }
}
