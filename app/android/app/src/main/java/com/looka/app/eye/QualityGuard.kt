package com.looka.app.eye

import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Quality guard, simple rules for now (plain Kotlin). Same rule order as Shaimaa's ml/quality/rules.py:
 * dark -> no_face -> head_angle (first failing rule sets the reason). Blur and reflection are not checked
 * here: rules.py's blur threshold rejected every normal photo in quality-001, and reflection is the MRL model.
 * NOT validated on children or on live phone video.
 */
object QualityGuard {
    const val DARK_MEAN = 40.0 // from ml/quality/rules.py (an untuned GUESS there too)
    /** Head turned away from the camera by more than this (yaw and pitch together) -> head_angle. GUESS, tune on the A36. */
    const val MAX_HEAD_ANGLE_DEG = 30.0

    data class Result(val reliable: Boolean, val reason: String?)

    fun check(brightness: Double, faceFound: Boolean, headAngleDeg: Double?): Result = when {
        brightness < DARK_MEAN -> Result(false, "dark")
        !faceFound -> Result(false, "no_face")
        headAngleDeg != null && headAngleDeg > MAX_HEAD_ANGLE_DEG -> Result(false, "head_angle")
        else -> Result(true, null)
    }

    /**
     * Angle (degrees) between the face's forward axis and the camera axis, from MediaPipe's 4x4 facial
     * transformation matrix (16 floats). Uses only elements that are the same in row- and column-major
     * order (index 10 = R22) plus the norm of the third row/column, so a scale in the matrix does not matter.
     * Covers yaw and pitch together; roll (head tilted sideways) is not counted.
     */
    /**
     * Head pitch (degrees) for the logs only, from two face landmarks (10 = top of the forehead,
     * 152 = chin; normalised x/y, z in the same scale as x): the angle of the forehead→chin line out of the image
     * plane, atan2(dz, dy) in pixels. 0 = face upright to the camera; positive = the chin is farther from the camera
     * than the forehead. Not used by any rule. (Laptop session 2026-11-24, tested in CnnBlinkDetectorTest.)
     */
    fun pitchDeg(foreheadY: Float, foreheadZ: Float, chinY: Float, chinZ: Float, imageW: Int, imageH: Int): Double? {
        val dy = (chinY - foreheadY).toDouble() * imageH
        val dz = (chinZ - foreheadZ).toDouble() * imageW
        if (dy == 0.0 && dz == 0.0) return null
        return Math.toDegrees(kotlin.math.atan2(dz, dy))
    }

    /**
     * T0 log only (not used for decisions): head pitch and yaw in degrees from the same matrix — the face's
     * forward axis (m[8], m[9], m[10]). APPROXIMATE, signs to be checked on the A36 (look down / turn left).
     */
    fun pitchYawDeg(m: FloatArray): Pair<Double, Double>? {
        if (m.size < 16) return null
        val x = m[8].toDouble(); val y = m[9].toDouble(); val z = m[10].toDouble()
        if (sqrt(x * x + y * y + z * z) <= 1e-6) return null
        val yaw = Math.toDegrees(kotlin.math.atan2(x, z))
        val pitch = Math.toDegrees(kotlin.math.atan2(-y, sqrt(x * x + z * z)))
        return pitch to yaw
    }

    fun headAngleDeg(m: FloatArray): Double? {
        if (m.size < 16) return null
        val norm = sqrt((m[8] * m[8] + m[9] * m[9] + m[10] * m[10]).toDouble())
        if (norm <= 1e-6) return null
        val cos = (m[10] / norm).coerceIn(-1.0, 1.0)
        return Math.toDegrees(acos(cos))
    }
}
