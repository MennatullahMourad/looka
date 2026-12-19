package com.looka.app.eye

/**
 * Decision engine: EyeState (once per second) -> EyeEvents. A port of the rules in
 * app/src/eye/engine.ts (MockEyeEngine.decide) with the same event names and payloads:
 * persistence, quality gate (no events while reliable=false), cooldown.
 *
 * Numbers are the mock defaults, not tuned on children (real numbers: PROJECT.md -> Decisions).
 * EXPERIMENTAL: low_blink, long_stare and eyes_tired depend on the temporary MediaPipe blendshape
 * blink detector (BlinkDetector), which is not validated on a phone front camera yet.
 * eyes_closed_ok (in-story breaks) is not produced here yet.
 */
class DecisionEngine(private val config: Config = Config()) {

    /**
     * low_blink numbers — Menna's decision 2026-11-22 (CONTRACT §5.10, slower and gentler), from the simulation
     * sim-F (a blink-rate drop needs minutes to be seen at ~1 false alarm per hour). Simulation only, NOT evidence
     * about children; to be reviewed on the A36. All low_blink numbers live here.
     */
    object LowBlinkRule {
        const val WINDOW_SEC = 300.0 // rolling blink-rate window for the decision: 5 min (was 60 s)
        const val RATIO = 0.6 // low when the 5-min rate < 0.6 × the child's baseline (unchanged)
        const val PERSISTENCE_SEC = 120.0 // the rate must stay low for 2 min (was 3 s)
        const val COOLDOWN_SEC = 900.0 // at most one low_blink per 15 min (was 20 s)

        /**
         * eyes_tired (Menna, 2026-11-23): its own cooldown, 15 min — it used the 20 s global cooldown, so after the
         * first one it came back every 20 s as a 60 s full-screen rest. After it fires, the blink-rate window starts
         * again from empty: 5 fresh minutes before low_blink / eyes_tired can fire again.
         */
        const val EYES_TIRED_COOLDOWN_SEC = 900.0
    }

    data class Config(
        val tooCloseCm: Double = 30.0,
        val backOkMarginCm: Double = 2.0, // back_ok only at tooCloseCm + margin (hysteresis, as in the mock)
        val persistenceSec: Double = 3.0, // too_close
        val cooldownSec: Double = 20.0, // too_close, long_stare, eyes_tired
        val lowBlinkRatio: Double = LowBlinkRule.RATIO,
        val lowBlinkWindowSec: Double = LowBlinkRule.WINDOW_SEC, // judge the blink rate only after a full window
        val lowBlinkPersistenceSec: Double = LowBlinkRule.PERSISTENCE_SEC,
        val lowBlinkCooldownSec: Double = LowBlinkRule.COOLDOWN_SEC,
        val eyesTiredCooldownSec: Double = LowBlinkRule.EYES_TIRED_COOLDOWN_SEC,
        val staringLimitSec: Int = 30,
    )

    private var tooCloseFor = 0.0
    private var lowBlinkFor = 0.0
    private var windowStartSec = 0.0 // start of the current blink-rate window (session start, or the last eyes_tired)
    private val lastFired = mutableMapOf<String, Double>()
    private var tooCloseAlertOpen = false

    /**
     * `now` = seconds since the session started; `dtSec` = time since the previous call.
     * `lowBlinkRate` = the blink rate over the low_blink window (5 min, EyeSignals.blinkRateWindowPerMin); the
     * EyeState's blinkRatePerMin stays the 60 s rate of CONTRACT §1. Defaults to it for old callers / tests.
     */
    fun decide(state: EyeState, dtSec: Double, now: Double, lowBlinkRate: Double? = state.blinkRatePerMin,
              baselineState: BaselineState = BaselineState.STABLE): List<EyeEvent> {
        val c = config
        val events = mutableListOf<EyeEvent>()

        // Quality gate: never fire while reliable=false, and forget partial persistence.
        if (!state.reliable) {
            tooCloseFor = 0.0
            lowBlinkFor = 0.0
            return events
        }

        // too_close / back_ok
        val d = state.distanceCm
        if (d != null && d < c.tooCloseCm) {
            tooCloseFor += dtSec
            if (tooCloseFor >= c.persistenceSec && cooledDown("too_close", now)) {
                events += fire("too_close", now, state.t, d)
                tooCloseAlertOpen = true
            }
        } else {
            tooCloseFor = 0.0
            if (tooCloseAlertOpen && d != null && d >= c.tooCloseCm + c.backOkMarginCm) {
                events += EyeEvent(state.t, "back_ok", d)
                tooCloseAlertOpen = false
            }
        }

        // low_blink / eyes_tired: suppressed entirely in LEARNING (< 30 qualifying minutes).
        // PROVISIONAL and STABLE: same behaviour — alert policy in CONTRACT §5.11 already grades severity.
        if (baselineState == BaselineState.LEARNING) {
            lowBlinkFor = 0.0
        } else {
            val rate = lowBlinkRate
            val baseline = state.blinkBaselinePerMin
            val windowFull = now - windowStartSec >= c.lowBlinkWindowSec
            val lowBlink = windowFull && rate != null && baseline != null && rate < baseline * c.lowBlinkRatio
            if (lowBlink) {
                lowBlinkFor += dtSec
                if (lowBlinkFor >= c.lowBlinkPersistenceSec && cooledDown("low_blink", now, c.lowBlinkCooldownSec)) {
                    events += fire("low_blink", now, state.t, rate)
                }
                if (lowBlinkFor >= c.lowBlinkPersistenceSec * 2 && cooledDown("eyes_tired", now, c.eyesTiredCooldownSec)) {
                    events += fire("eyes_tired", now, state.t, null)
                    windowStartSec = now
                    lowBlinkFor = 0.0
                }
            } else {
                lowBlinkFor = 0.0
            }
        }

        // long_stare — EXPERIMENTAL
        if (state.staringSec >= c.staringLimitSec && cooledDown("long_stare", now)) {
            events += fire("long_stare", now, state.t, state.staringSec.toDouble())
        }

        return events
    }

    /**
     * One LOOKA_EYE line per alert for the A36 review (Menna, 2026-11-24): only numbers, never frames or face data.
     * `rate5` = the 5-min blink rate low_blink / eyes_tired use; `fg` = LOOKA in front (web shows it) or not (overlay).
     */
    fun alertLog(e: EyeEvent, s: EyeState, rate5: Double?, fg: Boolean): String {
        val c = config
        val rule = when (e.type) {
            "too_close" -> "distance<${c.tooCloseCm.fmt()}cm for>=${c.persistenceSec.fmt()}s"
            "low_blink" -> "rate5<${c.lowBlinkRatio}xbaseline=${s.blinkBaselinePerMin?.let { (it * c.lowBlinkRatio).fmt() } ?: "-"}/min for>=${c.lowBlinkPersistenceSec.fmt()}s"
            "eyes_tired" -> "rate5<${c.lowBlinkRatio}xbaseline=${s.blinkBaselinePerMin?.let { (it * c.lowBlinkRatio).fmt() } ?: "-"}/min for>=${(c.lowBlinkPersistenceSec * 2).fmt()}s"
            "long_stare" -> "noBlink>=${c.staringLimitSec}s"
            else -> "-"
        }
        return "alert kind=${e.type} distanceCm=${s.distanceCm.fmt()} rate5PerMin=${rate5.fmt()} " +
            "rate60PerMin=${s.blinkRatePerMin.fmt()} baselinePerMin=${s.blinkBaselinePerMin.fmt()} " +
            "noBlinkSec=${s.staringSec} reliable=${s.reliable} reason=${s.reason ?: "-"} " +
            "face=${s.reason != "no_face"} fg=$fg threshold=$rule"
    }

    private fun Double?.fmt(): String = this?.let { String.format(java.util.Locale.US, "%.1f", it) } ?: "-"

    private fun cooledDown(type: String, now: Double, cooldownSec: Double = config.cooldownSec): Boolean {
        val last = lastFired[type] ?: return true
        return now - last >= cooldownSec
    }

    private fun fire(type: String, now: Double, t: Long, value: Double?): EyeEvent {
        lastFired[type] = now
        return EyeEvent(t, type, value)
    }
}


