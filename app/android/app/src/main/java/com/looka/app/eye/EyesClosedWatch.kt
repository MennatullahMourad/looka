package com.looka.app.eye

/**
 * eyes_closed_ok (CONTRACT v0.1 §2, used by the in-story "close your eyes" breaks): both eyes closed without
 * a break for >= 3 s, with a face and quality ok on every frame of the run. Plain Kotlin, unit-tested.
 *
 * Closed = mean(eyeBlinkLeft, eyeBlinkRight) >= 0.30, the default blink counter's close threshold
 * (BlendshapeBlinkDetector, rate15-002). Mean, not max: max would already pass with ONE eye closed (a wink, or
 * one eye hidden by the hand), and mean is the same score the blink rule was tuned on.
 * One event per closure (keeping the eyes shut longer gives no second event) and a 10 s cooldown between events.
 * Separate from the blink counter: it changes no blink count and no other event.
 */
class EyesClosedWatch(
    private val closeThreshold: Float = 0.30f,
    private val holdMs: Long = 3_000L,
    private val cooldownMs: Long = 10_000L,
) {
    private var closedSince: Long? = null
    private var firedThisClosure = false
    private var lastFiredAt: Long? = null

    /** One frame. `reliable` = face found and quality ok. Returns true when eyes_closed_ok fires on this frame. */
    fun onFrame(tMs: Long, reliable: Boolean, eyeBlinkLeft: Float, eyeBlinkRight: Float): Boolean {
        val closed = reliable && (eyeBlinkLeft + eyeBlinkRight) / 2f >= closeThreshold
        if (!closed) {
            closedSince = null
            firedThisClosure = false
            return false
        }
        val since = closedSince ?: tMs.also { closedSince = it }
        if (firedThisClosure || tMs - since < holdMs) return false
        val last = lastFiredAt
        if (last != null && tMs - last < cooldownMs) return false
        firedThisClosure = true
        lastFiredAt = tMs
        return true
    }
}
