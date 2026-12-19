package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** Same cases as app/src/eye/longBreak.test.ts. */
class LongBreakTest {
    private val S = 1000L
    private val MIN = 60 * S
    private val day = "2026-11-28"
    private val ok = EyeState(0, true, null, 40.0, 15.0, 15.0, 0, "sitting", "ok", 0.0, 0)
    private val close = ok.copy(distanceCm = 25.0)
    private val away = ok.copy(reliable = false, reason = "no_face", distanceCm = null)

    /** first (reason, t) seen in from..to, or null */
    private fun run(lb: LongBreak, s: EyeState, from: Long, to: Long, battery: Int? = 80, d: String = day): Pair<String, Long>? {
        var t = from
        while (t <= to) {
            lb.onSecond(s, battery, t, d)?.let { return it to t }
            t += S
        }
        return null
    }

    @Test fun secondBreakWithin30MinBecomesTheLongBreak() {
        val lb = LongBreak()
        lb.onNudge("break", 0)
        assertNull(run(lb, ok, 0, 10 * MIN))
        lb.onNudge("break", 10 * MIN)
        assertEquals("two_breaks" to 10 * MIN, run(lb, ok, 10 * MIN, 10 * MIN))
        assertEquals("two_breaks", lb.reason)
        assertEquals(300, lb.secondsLeft(10 * MIN))
        assertTrue(lb.active(10 * MIN + 299 * S))
        assertFalse(lb.active(10 * MIN + 300 * S))
    }

    @Test fun eyesStillTiredAfterABreak() {
        val lb = LongBreak()
        lb.onNudge("break", 0)
        assertNull(run(lb, ok, 0, 3 * MIN, 60))
        assertEquals("after_break" to 3 * MIN, run(lb, ok, 3 * MIN, 4 * MIN, 20))
    }

    @Test fun tooCloseFiveMinutesWithin15() {
        val lb = LongBreak()
        assertNull(run(lb, close, 0, 298 * S))
        assertEquals("close_long" to 299 * S, run(lb, close, 299 * S, 299 * S))
    }

    @Test fun threeStaresIn10Min() {
        val lb = LongBreak()
        lb.onEvent("long_stare", 0)
        lb.onEvent("long_stare", 4 * MIN)
        assertNull(run(lb, ok, 0, 5 * MIN))
        lb.onEvent("long_stare", 8 * MIN)
        assertEquals("stares" to 8 * MIN, run(lb, ok, 8 * MIN, 8 * MIN))
    }

    @Test fun ninetyMinutesResetBy5MinAway() {
        val lb = LongBreak()
        assertNull(run(lb, ok, 0, 60 * MIN))
        assertNull(run(lb, away, 60 * MIN + S, 65 * MIN + S))
        assertNull(run(lb, ok, 65 * MIN + 2 * S, 150 * MIN))
        assertEquals("continuous", run(lb, ok, 150 * MIN + S, 160 * MIN)?.first)
    }

    @Test fun twoADayQuietAfterOne() {
        val lb = LongBreak()
        assertEquals("close_long", run(lb, close, 0, 10 * MIN)?.first)
        assertTrue(lb.active(4 * MIN))
        assertNull(run(lb, close, 10 * MIN, 34 * MIN))
        assertEquals("close_long", run(lb, close, 35 * MIN, 50 * MIN)?.first)
        assertNull(run(lb, close, 90 * MIN, 200 * MIN))
        assertEquals("close_long", run(lb, close, 200 * MIN, 220 * MIN, 80, "2026-11-29")?.first)
    }

    @Test fun dailyCountSurvivesStorage() {
        val lb = LongBreak()
        lb.restore("$day,2")
        assertNull(run(lb, close, 0, 20 * MIN))
        assertEquals("$day,2", lb.stored())
    }
}
