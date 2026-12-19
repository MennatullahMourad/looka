package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ChildBaselineTest {
    @Test
    fun notReadyBefore30GoodMinutesThenTheMedian() {
        val b = ChildBaseline()
        repeat(29) { assertTrue(minute(b, blinks = 12)) }
        assertFalse(b.ready)
        assertNull(b.perMin)
        assertTrue(minute(b, blinks = 40)) // one odd minute
        assertTrue(b.ready)
        assertEquals(12.0, b.perMin!!, 1e-9)
    }

    @Test
    fun minutesWithTooFewReliableSecondsOrAnAlertAreLeftOut() {
        val b = ChildBaseline()
        assertFalse(minute(b, reliable = 30))
        assertFalse(minute(b, alert = true))
        assertEquals(0, b.minutesCollected)
        assertTrue(minute(b, reliable = 45, blinks = 9)) // 9 × 60 / 45 = 12
        assertEquals(1, b.minutesCollected)
    }

    @Test
    fun keptBetweenFloorAndCeilAndSurvivesSaving() {
        val low = ChildBaseline(List(30) { 2.0 })
        assertEquals(ChildBaseline.FLOOR, low.perMin!!, 1e-9)
        val saved = ChildBaseline(List(40) { 14.0 }).stored()
        val again = ChildBaseline(ChildBaseline.parse(saved))
        assertEquals(40, again.minutesCollected)
        assertEquals(14.0, again.perMin!!, 1e-9)
        assertEquals(emptyList<Double>(), ChildBaseline.parse("x,,-1"))
    }

    // --- BaselineState tests ---

    @Test
    fun learningWhileFewer30Minutes() {
        val b = ChildBaseline()
        assertEquals(BaselineState.LEARNING, b.state)
        repeat(29) { minute(b) }
        assertEquals(BaselineState.LEARNING, b.state)
        minute(b)
        assertEquals(BaselineState.PROVISIONAL, b.state) // 30 min, 1 day -> PROVISIONAL not STABLE
    }

    @Test
    fun provisionalAfter30MinBeforeStableThresholds() {
        val b = ChildBaseline(List(60) { 12.0 }, List(60) { "2026-12-14" })
        assertEquals(BaselineState.PROVISIONAL, b.state) // 60 min but only 1 day
    }

    @Test
    fun stableAfter120MinOn2DaysWithStableMedian() {
        val days = List(60) { "2026-12-13" } + List(60) { "2026-12-14" }
        val rates = List(120) { 12.0 }
        val b = ChildBaseline(rates, days)
        assertEquals(BaselineState.STABLE, b.state)
    }

    @Test
    fun notStableWhenMedianShiftsMoreThan10Percent() {
        val days = List(60) { "2026-12-13" } + List(60) { "2026-12-14" }
        // first 90 minutes: rate 10.0, last 30: rate 20.0 -> median shifts well over 10 %
        val rates = List(60) { 10.0 } + List(60) { 20.0 }
        val b = ChildBaseline(rates, days)
        assertEquals(BaselineState.PROVISIONAL, b.state)
    }

    @Test
    fun dayTrackingPersistsThroughStoredAndParsedDays() {
        val b = ChildBaseline()
        repeat(30) { minute(b, day = "2026-12-13") }
        repeat(90) { minute(b, day = "2026-12-14") }
        assertEquals(120, b.minutesCollected)
        val b2 = ChildBaseline(ChildBaseline.parse(b.stored()), ChildBaseline.parseDays(b.storedDays()))
        assertEquals(BaselineState.STABLE, b2.state)
    }

    @Test
    fun transitionLearningToProvisionalToStable() {
        val b = ChildBaseline()
        assertEquals(BaselineState.LEARNING, b.state)
        repeat(29) { minute(b, day = "2026-12-13") }
        assertEquals(BaselineState.LEARNING, b.state)
        minute(b, day = "2026-12-13") // 30th minute
        assertEquals(BaselineState.PROVISIONAL, b.state)
        // add 90 more on a second day: 120 total, stable median
        repeat(90) { minute(b, day = "2026-12-14") }
        assertEquals(BaselineState.STABLE, b.state)
    }

    private fun minute(b: ChildBaseline, reliable: Int = 60, blinks: Int = 12, alert: Boolean = false, day: String = ""): Boolean {
        if (alert) b.markAlert()
        var left = blinks
        var added = false
        for (s in 0 until 60) {
            val trusted = s < reliable
            val n = if (trusted && left > 0) 1 else 0
            if (trusted) left -= n
            added = b.onSecond(trusted, n, day)
        }
        return added
    }
}
