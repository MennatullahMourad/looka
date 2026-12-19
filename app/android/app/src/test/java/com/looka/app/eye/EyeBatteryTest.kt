package com.looka.app.eye

import org.junit.Assert.assertEquals
import org.junit.Test

/** Same cases as app/src/eye/eyeBattery.test.ts. */
class EyeBatteryTest {
    private val normal = EyeState(0, true, null, 40.0, 15.0, 15.0, 0, "sitting", "ok", 0.0, 0)
    private val away = normal.copy(reliable = false, reason = "no_face", distanceCm = null)
    private val t0 = 1_700_000_000_000L

    private fun run(b: EyeBattery, s: EyeState, seconds: Int, start: Long = t0): Int {
        var level = 0
        for (i in 1..seconds) level = b.onSecond(s, start + i * 1000L)
        return level
    }

    @Test fun drainFactors() {
        assertEquals(1.0, EyeBattery.drainFactor(normal), 1e-9)
        assertEquals(2.0, EyeBattery.drainFactor(normal.copy(distanceCm = 25.0)), 1e-9)
        assertEquals(3.0, EyeBattery.drainFactor(normal.copy(distanceCm = 15.0)), 1e-9)
        assertEquals(1.5, EyeBattery.drainFactor(normal.copy(blinkRatePerMin = 6.0)), 1e-9)
        assertEquals(1.3, EyeBattery.drainFactor(normal.copy(lighting = "dark")), 1e-9)
        assertEquals(0.0, EyeBattery.drainFactor(away), 1e-9)
        assertEquals(1.0, EyeBattery.drainFactor(normal.copy(reliable = false, reason = "head_angle", distanceCm = null)), 1e-9)
    }

    @Test fun normalUseEmptiesIn90Minutes() {
        assertEquals(50, run(EyeBattery(100.0, t0), normal, 45 * 60))
        assertEquals(0, run(EyeBattery(100.0, t0), normal, 90 * 60))
    }

    @Test fun tooCloseTwiceAsFast() {
        assertEquals(0, run(EyeBattery(100.0, t0), normal.copy(distanceCm = 25.0), 45 * 60))
    }

    @Test fun eachAlertTakesFive() {
        val b = EyeBattery(50.0, t0)
        b.onAlert()
        b.onAlert()
        assertEquals(40.0, b.level, 1e-9)
    }

    @Test fun twoMinuteBreakGivesBackHalf() {
        val b = EyeBattery(20.0, t0)
        b.startRest(120, t0)
        assertEquals(70, run(b, normal, 120))
    }

    @Test fun awayFillsInTenMinutesAlsoAcrossAGap() {
        assertEquals(50, run(EyeBattery(0.0, t0), away, 5 * 60))
        assertEquals(60, EyeBattery(0.0, t0).onSecond(normal, t0 + 6 * 60_000L))
    }

    @Test fun clampedAndStored() {
        val b = EyeBattery(100.0, t0)
        b.startRest(600, t0)
        assertEquals(100, run(b, normal, 60))
        assertEquals(100.0, EyeBattery.parse(b.stored()).level, 0.01)
        assertEquals(100.0, EyeBattery.parse("junk").level, 0.0)
    }

    @Test fun moods() {
        assertEquals(listOf("good", "ok", "tired", "empty"), listOf(80, 30, 12, 5).map(EyeBattery::mood))
    }
}
