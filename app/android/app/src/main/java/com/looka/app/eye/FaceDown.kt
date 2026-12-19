package com.looka.app.eye

/**
 * Camera off while the phone lies face down (architecture v2, Menna 2026-11-28: "camera off when the phone lies
 * face down"). Plain Kotlin, fed by the proximity sensor and the accelerometer; the service pauses / resumes the camera.
 *
 * Face down = the proximity sensor says NEAR (the screen side touches the table) AND gravity points out of the screen
 * (accelerometer z <= DOWN_Z m/s², about -9.8 when flat face down), both without a break for HOLD_MS.
 * Picked up = either one stops (proximity FAR, or z >= UP_Z): resume at once. The gap between DOWN_Z and UP_Z keeps a
 * slightly tilted phone from switching on and off.
 * A phone without a proximity sensor never pauses (`near` stays null): we do not guess from the accelerometer alone,
 * because a child lying on their back holds the phone screen-down above their face.
 */
class FaceDownDetector(
    private val holdMs: Long = HOLD_MS,
    private val downZ: Float = DOWN_Z,
    private val upZ: Float = UP_Z,
) {
    companion object {
        const val HOLD_MS = 3_000L
        const val DOWN_Z = -7.0f // m/s²; flat face down is about -9.8
        const val UP_Z = -4.0f
    }

    private var near: Boolean? = null
    private var z: Float? = null
    private var downSinceMs: Long? = null

    /** True while the camera should stay off. */
    var paused = false
        private set

    fun onProximity(tMs: Long, isNear: Boolean): Boolean { near = isNear; return update(tMs) }

    fun onAccelZ(tMs: Long, zMs2: Float): Boolean { z = zMs2; return update(tMs) }

    /** Re-checks the hold time (also called once a second); returns true when `paused` changed. */
    fun update(tMs: Long): Boolean {
        val n = near
        val zz = z
        if (paused) {
            if (n != true || zz == null || zz >= upZ) {
                paused = false
                downSinceMs = null
                return true
            }
            return false
        }
        val down = n == true && zz != null && zz <= downZ
        if (!down) {
            downSinceMs = null
            return false
        }
        val since = downSinceMs ?: tMs.also { downSinceMs = it }
        if (tMs - since >= holdMs) {
            paused = true
            return true
        }
        return false
    }
}
