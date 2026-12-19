package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.time.LocalDateTime
import java.time.ZoneId

/** Mirrors the 11 tests of app/src/lib/transition.test.ts. */
class TransitionTest {
    private val zone: ZoneId = ZoneId.of("Africa/Cairo")
    private val study = "19:30"
    private val sleep = "21:30"
    private val max = Transition.Config().maxDim

    /** Local time on a fixed day (2026-11-03, like the web tests). */
    private fun at(h: Int, m: Int, s: Int = 0, day: Int = 3) =
        LocalDateTime.of(2026, 11, day, h, m, s).atZone(zone).toInstant().toEpochMilli()

    private fun phase(now: Long, studyAt: String = study, sleepAt: String = sleep, highLoad: Boolean = false, handled: Set<Long> = emptySet()) =
        Transition.phase(now, studyAt, sleepAt, highLoad = highLoad, handled = handled, zone = zone)

    @Test
    fun readsValidTimesAndRejectsBadOnes() {
        assertEquals(19 * 60 + 30, Transition.parseHHmm("19:30"))
        assertEquals(7 * 60 + 5, Transition.parseHHmm("7:05"))
        assertEquals(0, Transition.parseHHmm("00:00"))
        assertNull(Transition.parseHHmm("24:00"))
        assertNull(Transition.parseHHmm("7:5"))
        assertNull(Transition.parseHHmm("abc"))
    }

    @Test
    fun shows12HourTimesLikeTheParentPage() {
        assertEquals("7:30 م", Transition.formatHHmm12("19:30"))
        assertEquals("12:15 ص", Transition.formatHHmm12("00:15"))
        assertEquals("12:00 م", Transition.formatHHmm12("12:00"))
        assertEquals("bad", Transition.formatHHmm12("bad"))
    }

    @Test
    fun isIdleLongBeforeTheTime() {
        assertEquals(Transition.Phase.Idle, phase(at(18, 0)))
    }

    @Test
    fun warnsFrom30MinutesBeforeUntilTheLast5() {
        assertEquals(Transition.Phase.Idle, phase(at(18, 59, 59)))
        assertEquals(Transition.Phase.Warn("study", at(19, 30), 30 * 60_000L), phase(at(19, 0)))
        assertTrue(phase(at(19, 19, 59)) is Transition.Phase.Warn)
        val d = phase(at(19, 20)) as Transition.Phase.Dim
        assertEquals(Transition.Config().minDim, d.level, 1e-9)
    }

    @Test
    fun startsEarlierWhenTheVisualLoadIsHigh() {
        assertEquals(Transition.Phase.Idle, phase(at(18, 50)))
        assertTrue(phase(at(18, 50), highLoad = true) is Transition.Phase.Warn)
    }

    @Test
    fun dimsGraduallyInTheLast10MinutesVisibleFromTheStart() {
        val min = Transition.Config().minDim
        val start = phase(at(19, 20, 1)) as Transition.Phase.Dim
        val middle = phase(at(19, 25)) as Transition.Phase.Dim
        val end = phase(at(19, 29, 59)) as Transition.Phase.Dim
        assertEquals("study", start.kind)
        assertEquals((min + max) / 2, middle.level, 0.006)
        assertTrue(start.level >= min && start.level < min + 0.01)
        assertTrue(end.level <= max)
        assertTrue(end.level > 0.59)
    }

    @Test
    fun isDueAtTheTimeAndStaysDueForLockHoldMinThenLetsGo() {
        assertEquals(Transition.Phase.Due("study", at(19, 30)), phase(at(19, 30)))
        assertTrue(phase(at(20, 29)) is Transition.Phase.Due)
        // 20:30 is also 60 min before sleep at 21:30 -> idle (warn starts at 21:00)
        assertEquals(Transition.Phase.Idle, phase(at(20, 30)))
    }

    @Test
    fun skipsATransitionTheParentAlreadyUnlocked() {
        val handled = setOf(at(19, 30))
        assertEquals(Transition.Phase.Idle, phase(at(19, 31), handled = handled))
        val p = phase(at(21, 0), handled = handled) as Transition.Phase.Warn
        assertEquals("sleep", p.kind)
    }

    @Test
    fun handlesATimeJustAfterMidnightSeenFromTheEveningBefore() {
        val p = phase(at(23, 50), sleepAt = "00:10") as Transition.Phase.Warn
        assertEquals("sleep", p.kind)
        assertEquals(at(0, 10, day = 4), p.at)
    }

    @Test
    fun prefersTheMostUrgentTransitionWhenTwoOverlap() {
        val p1 = phase(at(19, 28), sleepAt = "19:50") as Transition.Phase.Dim
        assertEquals("study", p1.kind)
        val p2 = phase(at(19, 31), sleepAt = "19:50") as Transition.Phase.Due
        assertEquals("study", p2.kind)
    }

    @Test
    fun aSwitchedOffTransitionNeverWarnsDimsOrLocks() {
        // studyOn = false (CONTRACT v0.2 §5.9): no reminder, no dim, no lock for study; sleep still works
        fun off(t: Long) = Transition.phase(t, study, sleep, studyOn = false, zone = zone)
        assertEquals(Transition.Phase.Idle, off(at(19, 0))) // would be warn
        assertEquals(Transition.Phase.Idle, off(at(19, 27))) // would be dim
        assertEquals(Transition.Phase.Idle, off(at(19, 31))) // would be due (lock)
        assertTrue(off(at(21, 0)) is Transition.Phase.Warn) // sleep is on
        assertEquals(Transition.Phase.Idle, Transition.phase(at(21, 27), study, sleep, sleepOn = false, zone = zone))
        // switched off mid-dim: the next check is Idle -> the service takes the dim back to 0 and never locks
        assertTrue(phase(at(19, 27)) is Transition.Phase.Dim)
        assertEquals(Transition.Phase.Idle, off(at(19, 27)))
    }

    @Test
    fun missingSwitchesMeanOn() {
        // defaults of Transition.phase (and EyePrefs / setSchedule): missing = true
        assertTrue(Transition.phase(at(19, 27), study, sleep, zone = zone) is Transition.Phase.Dim)
        assertTrue(Transition.phase(at(19, 31), study, sleep, zone = zone) is Transition.Phase.Due)
    }

    @Test
    fun ignoresAnInvalidTimeInsteadOfCrashing() {
        assertEquals(Transition.Phase.Idle, phase(at(19, 0), studyAt = "x", sleepAt = ""))
    }

    @Test
    fun minutesLeftCountsUpAndNeverGoesBelowZero() {
        assertEquals(5, Transition.minutesLeft(4 * 60_000L + 10_000L))
        assertEquals(5, Transition.minutesLeft(5 * 60_000L))
        assertEquals(0, Transition.minutesLeft(0))
        assertEquals(0, Transition.minutesLeft(-3000))
    }
}
