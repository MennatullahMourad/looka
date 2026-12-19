package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MinuteNoveltyTest {
    /** one minute: `trusted` trusted seconds with `blinks` blinks spread over them, at `dist` cm */
    private fun minute(n: MinuteNovelty, blinks: Int, dist: Double, trusted: Int = 60): MinuteNovelty.Minute? {
        var left = blinks
        var out: MinuteNovelty.Minute? = null
        for (s in 0 until 60) {
            val t = s < trusted
            val b = if (t && left > 0) 1 else 0
            if (t) left -= b
            out = n.onSecond(t, b, if (t) dist else null)
        }
        return out
    }

    @Test fun noVerdictUntil30NormalMinutes() {
        val n = MinuteNovelty()
        repeat(29) { assertNull(minute(n, 15, 40.0)!!.blinkZ) }
        val m = minute(n, 15, 40.0)!!
        assertNull(m.blinkZ) // the 30th minute is judged against 29
        assertNotNull(minute(n, 15, 40.0)!!.blinkZ)
    }

    @Test fun fewerBlinksOrCloserThanUsualIsUnusual() {
        val n = MinuteNovelty()
        repeat(40) { i -> minute(n, 14 + i % 3, 38.0 + i % 4) }
        assertFalse(minute(n, 15, 39.0)!!.unusual)
        val low = minute(n, 5, 39.0)!!
        assertTrue(low.unusual)
        assertTrue(minute(n, 15, 25.0)!!.unusual)
        // more blinks / farther is not "worse"
        assertFalse(minute(n, 30, 55.0)!!.unusual)
        assertEquals(41, low.history) // 41 normal minutes; the unusual one is not added
    }

    @Test fun historySurvivesStorage() {
        val n = MinuteNovelty()
        repeat(35) { i -> minute(n, 14 + i % 3, 38.0 + i % 4) }
        val back = MinuteNovelty(n.stored())
        assertEquals(n.stored(), back.stored())
        assertTrue(minute(back, 5, 39.0)!!.unusual) // judged at once, no new 30-minute warm-up
    }

    @Test fun minuteWithFewTrustedSecondsIsSkipped() {
        assertNull(minute(MinuteNovelty(), 10, 40.0, trusted = 30))
    }
}
