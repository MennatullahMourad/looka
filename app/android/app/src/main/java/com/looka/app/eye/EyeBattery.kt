package com.looka.app.eye

import kotlin.math.roundToInt

/**
 * Looka's eye battery (architecture v2, Menna 2026-11-28). Same rules as app/src/eye/eyeBattery.ts.
 * Empties while the child looks at the screen (faster when too close, blinking much less than their own
 * baseline, or in the dark); fills during rest / break screens, the lock, and while the child is away.
 * Normal use empties it in 90 min (Menna 2026-11-28), each alert takes 5, a 2-minute break gives back half.
 * Not medical: simple, explainable rules.
 */
class EyeBattery(level: Double = FULL, private var lastMs: Long? = null) {
    companion object {
        const val FULL = 100.0
        const val DRAIN_MIN = 90.0
        const val ALERT_COST = 5.0
        const val CLOSE_CM = 30.0
        const val VERY_CLOSE_CM = 20.0
        const val LOW_BLINK_RATIO = 0.6
        const val DARK_EXTRA = 0.3
        const val REST_FULL_MIN = 4.0
        const val AWAY_FULL_MIN = 10.0
        const val GAP_SEC = 5.0

        /** good >= 50, ok >= 25, tired >= 10, else empty (same as batteryMood in TS). */
        fun mood(level: Int) = when {
            level >= 50 -> "good"
            level >= 25 -> "ok"
            level >= 10 -> "tired"
            else -> "empty"
        }

        /** How many times faster than normal it empties this second; 0 = not looking at the screen. */
        fun drainFactor(s: EyeState): Double {
            if (s.reason == "no_face") return 0.0
            if (!s.reliable) return if (s.lighting == "dark") 1 + DARK_EXTRA else 1.0
            var f = 1.0
            s.distanceCm?.let { d -> if (d < VERY_CLOSE_CM) f += 2 else if (d < CLOSE_CM) f += 1 }
            val rate = s.blinkRatePerMin
            val base = s.blinkBaselinePerMin
            if (rate != null && base != null && base > 0 && rate < LOW_BLINK_RATIO * base) f += 0.5
            if (s.lighting == "dark") f += DARK_EXTRA
            return f
        }

        /** "level,lastMs" from storage; a full battery when missing or broken. */
        fun parse(s: String?): EyeBattery {
            val parts = s?.split(",") ?: return EyeBattery()
            val a = parts.getOrNull(0)?.toDoubleOrNull()
            val b = parts.getOrNull(1)?.toLongOrNull()
            return if (a == null || b == null || b <= 0) EyeBattery() else EyeBattery(a, b)
        }
    }

    var level: Double = level.coerceIn(0.0, FULL)
        private set
    private var restUntilMs = 0L

    /** A rest / break screen started: the next [seconds] count as rest. */
    fun startRest(seconds: Int, nowMs: Long) {
        restUntilMs = maxOf(restUntilMs, nowMs + seconds * 1000L)
    }

    /** An alert was shown to the child (nudge hint / full / rest). */
    fun onAlert() {
        level = (level - ALERT_COST).coerceAtLeast(0.0)
    }

    private fun away(sec: Double) {
        level += sec * FULL / (AWAY_FULL_MIN * 60)
    }

    /** Once a second with the latest state (nowMs = wall clock); returns the rounded level. */
    fun onSecond(s: EyeState, nowMs: Long): Int {
        val gap = lastMs?.let { (nowMs - it) / 1000.0 } ?: 1.0
        lastMs = nowMs
        if (gap > GAP_SEC) away(gap - 1)
        val f = drainFactor(s)
        when {
            nowMs < restUntilMs -> level += FULL / (REST_FULL_MIN * 60)
            f == 0.0 -> away(1.0)
            else -> level -= f * FULL / (DRAIN_MIN * 60)
        }
        level = level.coerceIn(0.0, FULL)
        return level.roundToInt()
    }

    fun stored(): String = String.format(java.util.Locale.US, "%.2f,%d", level, lastMs ?: 0L)
}
