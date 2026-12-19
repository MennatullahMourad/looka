package com.looka.app.eye

/**
 * docs/CONTRACT.md v0.1 §1–2 in Kotlin (same field names and string values as app/src/eye/types.ts).
 * Plain Kotlin, no Android classes, so the signal code and the decision engine can be unit-tested.
 */
data class EyeState(
    val t: Long, // unix ms
    val reliable: Boolean,
    val reason: String?, // "no_face" | "head_angle" | "dark" | "blur" | "reflection"
    val distanceCm: Double?, // null when not reliable
    val blinkRatePerMin: Double?, // rolling 60 s window
    val blinkBaselinePerMin: Double?, // child's own baseline this session
    val staringSec: Int, // seconds since last blink
    val posture: String, // "sitting" | "tilted" | "lying" | "unknown"
    val lighting: String, // "ok" | "dark"
    val sessionMin: Double,
    val visualLoad: Int, // 0-100
    val eyeBattery: Int? = null, // NOT in CONTRACT v0.2 — draft: Looka's eye battery 0-100 (EyeBattery.kt)
    // CONTRACT §5.1 (agreed 2026-11-30): same rules as confidenceOf() in app/src/eye/confidence.ts
    val confidence: String = "not_sure", // "confident" | "not_sure" | "not_visible" | "monitoring_blocked"
    val distanceCalibrated: Boolean = false, // true after a successful calibrate() with the child's own iris
    // Menna 2026-12-14: not in CONTRACT yet — optional until confirmed with Shaimaa; null = unknown (< 30 qualifying min).
    val baselineState: String? = null, // "LEARNING" | "PROVISIONAL" | "STABLE"
)

/**
 * CONTRACT §5.1 `confidence`, the same order as confidenceOf() in app/src/eye/confidence.ts:
 * service not running -> monitoring_blocked; reliable = false -> not_visible; no child iris scale (distance from
 * the adult 1.17 cm iris, §5.2) -> not_sure; otherwise confident.
 */
fun confidenceOf(running: Boolean, reliable: Boolean, distanceCalibrated: Boolean): String = when {
    !running -> "monitoring_blocked"
    !reliable -> "not_visible"
    !distanceCalibrated -> "not_sure"
    else -> "confident"
}

data class EyeEvent(
    val t: Long,
    val type: String, // too_close | back_ok | low_blink | long_stare | eyes_tired | eyes_closed_ok
    val value: Double? = null,
)

internal fun round1(x: Double) = Math.round(x * 10) / 10.0

