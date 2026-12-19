package com.looka.app.eye

/**
 * calibrate({ knownDistanceCm }): collects iris px of reliable frames from the running service
 * (~30 frames ≈ 2 s at 15 fps), needs at least 15. Numbers from Shaimaa's CONTRACT v0.2 draft (not agreed yet).
 * Plain Kotlin; the service feeds it and enforces the timeout.
 */
class Calibration(val knownDistanceCm: Double) {
    companion object {
        const val TARGET_FRAMES = 30
        const val MIN_FRAMES = 15
        const val TIMEOUT_MS = 10_000L
        /** CONTRACT §5.3 `not_reliable`: no reliable frame at all within this time -> stop early. */
        const val NOT_RELIABLE_MS = 5_000L
        /** Valid ruler range (CONTRACT §5.3, agreed 2026-11-30: 20–60 cm). */
        fun validDistance(cm: Double?) = cm != null && cm in 20.0..60.0
    }

    sealed class Outcome {
        data class Ok(val scalePxCm: Double, val samples: Int) : Outcome()
        /** CONTRACT §5.3: "bad_distance" | "not_enough_samples" | "not_reliable" | "timeout"; the plugin also
         *  sends "not_running" (no service) and "replaced" (a newer calibrate() started) — not in §5.3. */
        data class Failed(val error: String) : Outcome()
    }

    /** Called NOT_RELIABLE_MS after the start: not_reliable when no reliable frame came at all, else null (go on). */
    fun checkNotReliable(): Outcome? = if (samples.isEmpty()) Outcome.Failed("not_reliable") else null

    private val samples = mutableListOf<Double>()
    val count get() = samples.size

    /** Add the iris px of one reliable frame. Returns true when enough frames are collected. */
    fun add(irisPx: Double): Boolean {
        if (irisPx > 0) samples += irisPx
        return samples.size >= TARGET_FRAMES
    }

    /** `timedOut`: the timeout ended the collection (or the service stopped). */
    fun finish(timedOut: Boolean): Outcome = when {
        samples.size >= MIN_FRAMES -> Outcome.Ok(Distance.scaleFrom(knownDistanceCm, samples), samples.size)
        timedOut -> Outcome.Failed("timeout")
        else -> Outcome.Failed("not_enough_samples")
    }
}
