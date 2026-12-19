package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class DecisionEngineTest {

    private fun state(
        sec: Int,
        reliable: Boolean = true,
        distanceCm: Double? = 40.0,
        rate: Double? = 16.0,
        baseline: Double? = 16.0,
        staringSec: Int = 2,
    ) = EyeState(
        t = 1_000L * sec, reliable = reliable, reason = if (reliable) null else "no_face",
        distanceCm = if (reliable) distanceCm else null, blinkRatePerMin = rate, blinkBaselinePerMin = baseline,
        staringSec = staringSec, posture = "unknown", lighting = "ok", sessionMin = sec / 60.0, visualLoad = 10,
    )

    /** Runs seconds [from, to) through the engine and returns every event with the second it fired. */
    private fun run(engine: DecisionEngine, from: Int, to: Int, make: (Int) -> EyeState): List<Pair<Int, EyeEvent>> =
        (from until to).flatMap { s -> engine.decide(make(s), 1.0, s.toDouble()).map { s to it } }

    @Test
    fun alertLogLineHasTheTriggeringNumbersAndTheThreshold() {
        val e = DecisionEngine()
        val close = e.alertLog(EyeEvent(1L, "too_close", 25.0), state(3, distanceCm = 25.0), 15.0, fg = false)
        assertEquals(
            "alert kind=too_close distanceCm=25.0 rate5PerMin=15.0 rate60PerMin=16.0 baselinePerMin=16.0 noBlinkSec=2 " +
                "reliable=true reason=- face=true fg=false threshold=distance<30.0cm for>=3.0s",
            close,
        )
        val blink = e.alertLog(EyeEvent(1L, "low_blink", 8.0), state(420, rate = 9.0), 8.0, fg = true)
        assertTrue(blink, blink.contains("rate5PerMin=8.0") && blink.contains("threshold=rate5<0.6xbaseline=9.6/min for>=120.0s"))
        val stare = e.alertLog(EyeEvent(1L, "long_stare", 21.0), state(30, staringSec = 21), null, fg = true)
        assertTrue(stare, stare.contains("noBlinkSec=21") && stare.contains("rate5PerMin=-") && stare.endsWith("threshold=noBlink>=30s"))
    }

    @Test
    fun tooCloseNeedsThreeSecondsAndCarriesDistance() {
        val e = DecisionEngine()
        val events = run(e, 1, 6) { state(it, distanceCm = 25.0) }
        assertEquals(listOf(3), events.filter { it.second.type == "too_close" }.map { it.first })
        assertEquals(25.0, events.first().second.value!!, 0.0)
    }

    @Test
    fun tooCloseRespectsCooldown() {
        val e = DecisionEngine()
        val events = run(e, 1, 30) { state(it, distanceCm = 25.0) }
        assertEquals(listOf(3, 23), events.filter { it.second.type == "too_close" }.map { it.first })
    }

    @Test
    fun backOkOnlyAfterTooCloseAndWithMargin() {
        val e = DecisionEngine()
        assertTrue(run(e, 1, 5) { state(it, distanceCm = 40.0) }.isEmpty()) // no alert open -> no back_ok
        run(e, 5, 8) { state(it, distanceCm = 25.0) }
        assertTrue(run(e, 8, 9) { state(it, distanceCm = 31.0) }.isEmpty()) // inside the 2 cm margin
        val back = run(e, 9, 11) { state(it, distanceCm = 35.0) }
        assertEquals(listOf("back_ok"), back.map { it.second.type })
        assertEquals(35.0, back.first().second.value!!, 0.0)
    }

    @Test
    fun qualityGateBlocksEventsAndResetsPersistence() {
        val e = DecisionEngine()
        run(e, 1, 3) { state(it, distanceCm = 25.0) } // 2 s close
        assertTrue(run(e, 3, 10) { state(it, reliable = false, staringSec = 50) }.isEmpty())
        // persistence starts again from 0 after the unreliable gap
        val events = run(e, 10, 13) { state(it, distanceCm = 25.0) }
        assertEquals(listOf(12), events.filter { it.second.type == "too_close" }.map { it.first })
    }

    @Test
    fun lowBlinkNewNumbersFullWindowTwoMinutesThenFifteenMinuteCooldown() {
        // decision 2026-11-22: 5-min window, ratio 0.6, 2 min persistence, 15 min cooldown
        val e = DecisionEngine()
        val events = run(e, 1, 1500) { state(it, rate = 5.0, staringSec = 2) } // 5 < 0.6 × 16 the whole time
        val lowBlinks = events.filter { it.second.type == "low_blink" }.map { it.first }
        // nothing before the full 5-min window (300 s) + 2 min of a low rate: first at 300 + 119 = 419
        assertEquals(listOf(419, 419 + 900), lowBlinks)
        assertEquals(5.0, events.first { it.second.type == "low_blink" }.second.value!!, 0.0)
        // eyes_tired: low for twice the low_blink persistence (240 s) -> first at 539
        assertEquals(539, events.first { it.second.type == "eyes_tired" }.first)
    }

    @Test
    fun eyesTiredOnceThenNotAgainForFifteenMinutesWhileTheRateStaysLow() {
        // Menna 2026-11-23: own 15 min cooldown (it used to repeat every 20 s)
        val e = DecisionEngine()
        val events = run(e, 1, 539 + 900) { state(it, rate = 5.0) } // low the whole time
        val tired = events.filter { it.second.type == "eyes_tired" }.map { it.first }
        assertEquals(listOf(539), tired) // once in the 15 min after it
        val later = run(e, 539 + 900, 539 + 1200) { state(it, rate = 5.0) }
        assertEquals(1, later.count { it.second.type == "eyes_tired" }) // allowed again after 15 min
    }

    @Test
    fun afterEyesTiredNothingUntilAFreshFiveMinuteWindowHasFilled() {
        // short cooldowns so only the fresh-window rule can hold the alerts back
        val e = DecisionEngine(DecisionEngine.Config(lowBlinkCooldownSec = 1.0, eyesTiredCooldownSec = 1.0))
        val first = run(e, 1, 540) { state(it, rate = 5.0) }
        assertEquals(539, first.first { it.second.type == "eyes_tired" }.first)
        // the window restarts at 539: nothing in the next 5 minutes although the rate stays low
        val during = run(e, 540, 539 + 300) { state(it, rate = 5.0) }
        assertTrue(during.none { it.second.type == "low_blink" || it.second.type == "eyes_tired" })
        // window full again at 839, then 2 min of a low rate -> low_blink at 839 + 119
        val after = run(e, 539 + 300, 1100) { state(it, rate = 5.0) }
        assertEquals(958, after.first { it.second.type == "low_blink" }.first)
    }

    @Test
    fun noLowBlinkBeforeTwoMinutesOfALowRate() {
        val e = DecisionEngine()
        run(e, 1, 300) { state(it, rate = 16.0) } // full window, normal rate
        // low for 110 s, one normal second, low again: the 2 min start again
        assertTrue(run(e, 300, 410) { state(it, rate = 5.0) }.none { it.second.type == "low_blink" })
        assertTrue(run(e, 410, 411) { state(it, rate = 16.0) }.isEmpty())
        val events = run(e, 411, 600) { state(it, rate = 5.0) }
        assertEquals(listOf(530), events.filter { it.second.type == "low_blink" }.map { it.first })
    }

    @Test
    fun lowBlinkUsesTheWindowRateNotTheSixtySecondRate() {
        val e = DecisionEngine()
        // the 60 s rate in the EyeState is low, but the 5-min rate passed by the service is normal -> nothing
        val events = (1 until 700).flatMap { s -> e.decide(state(s, rate = 5.0), 1.0, s.toDouble(), lowBlinkRate = 16.0) }
        assertTrue(events.none { it.type == "low_blink" || it.type == "eyes_tired" })
    }

    @Test
    fun noLowBlinkWithoutBaselineOrAboveRatio() {
        val e = DecisionEngine()
        assertTrue(run(e, 300, 700) { state(it, rate = 5.0, baseline = null) }.isEmpty())
        assertTrue(run(e, 700, 1000) { state(it, rate = 10.0, baseline = 16.0) }.isEmpty()) // 10 >= 0.6 * 16
    }

    @Test
    fun longStareAtLimitWithCooldown() {
        val e = DecisionEngine()
        val events = run(e, 1, 55) { state(it, staringSec = it) }
        assertEquals(listOf(30, 50), events.filter { it.second.type == "long_stare" }.map { it.first })
        assertEquals(30.0, events.first().second.value!!, 0.0)
    }
    // --- BaselineState tests ---

    /** low_blink and eyes_tired must be completely suppressed in LEARNING state. */
    @Test
    fun lowBlinkSuppressedInLearning() {
        val e = DecisionEngine(DecisionEngine.Config(
            lowBlinkWindowSec = 5.0, lowBlinkPersistenceSec = 2.0, lowBlinkCooldownSec = 20.0,
        ))
        // rate = 5 (< 0.6 × 16 = 9.6) -> would fire if not LEARNING
        val lowState = { s: Int -> state(s, rate = 5.0, baseline = 16.0) }
        val events = (0 until 15).flatMap { s ->
            e.decide(lowState(s), 1.0, s.toDouble(), lowBlinkRate = 5.0, baselineState = BaselineState.LEARNING)
        }
        assertTrue("low_blink must not fire in LEARNING", events.none { it.type == "low_blink" })
        assertTrue("eyes_tired must not fire in LEARNING", events.none { it.type == "eyes_tired" })
    }

    @Test
    fun lowBlinkFiresInProvisional() {
        val e = DecisionEngine(DecisionEngine.Config(
            lowBlinkWindowSec = 5.0, lowBlinkPersistenceSec = 2.0, lowBlinkCooldownSec = 20.0,
        ))
        val lowState = { s: Int -> state(s, rate = 5.0, baseline = 16.0) }
        val events = (0 until 12).flatMap { s ->
            e.decide(lowState(s), 1.0, s.toDouble(), lowBlinkRate = 5.0, baselineState = BaselineState.PROVISIONAL)
        }
        assertTrue("low_blink must fire in PROVISIONAL", events.any { it.type == "low_blink" })
    }

    @Test
    fun tooCloseAndLongStareUnaffectedByLearning() {
        val e = DecisionEngine(DecisionEngine.Config(persistenceSec = 1.0, staringLimitSec = 3))
        val closeStare = { s: Int -> state(s, distanceCm = 20.0, staringSec = 5) }
        val events = (0 until 5).flatMap { s ->
            e.decide(closeStare(s), 1.0, s.toDouble(), baselineState = BaselineState.LEARNING)
        }
        assertTrue("too_close must still fire in LEARNING", events.any { it.type == "too_close" })
        assertTrue("long_stare must still fire in LEARNING", events.any { it.type == "long_stare" })
    }
}
