package com.looka.app.eye

import kotlin.math.hypot

/**
 * Eye-to-screen distance from the iris size (pinhole camera). NOT VALIDATED: no ruler test on the A36
 * yet, not on children. Formulas follow Shaimaa's ml/distance/ (she owns that folder; do not change it here
 * without her):
 *   iris_px.py      eye_diameter_px  = mean of the two edge-to-edge distances of one iris (landmarks 468–477)
 *   distance.py     distance_cm      = focal_px * real_size_cm / measured_px
 *                   calibrate_iris_scale = median(iris px) * known_distance_cm; distance = scale / iris px
 */
object Distance {
    /**
     * Before calibrate(): average iris diameter. 1.17 cm is an ADULT average, NOT validated for children
     * (Menna's decision 2026-11-03; Shaimaa's CONTRACT v0.2 draft proposes distanceCm = null instead —
     * open point in PROJECT.md).
     */
    const val AVERAGE_IRIS_CM = 1.17
    /** Smaller irises are too noisy to trust (MIN_IRIS_PX in ml/distance/iris_px.py, a GUESS there). */
    const val MIN_IRIS_PX = 8.0

    /**
     * Iris diameter in px, mean of both eyes. `iris` = normalised (x, y) of landmarks 468..477 in order
     * (20 floats: x468, y468, x469, y469, ...). Edge pairs a<->c and b<->d are opposite (iris_px.py).
     */
    fun irisPx(iris: FloatArray, width: Int, height: Int): Double? {
        if (iris.size < 20 || width <= 0 || height <= 0) return null
        fun eye(base: Int): Double {
            fun x(k: Int) = iris[2 * (base + k)] * width.toDouble()
            fun y(k: Int) = iris[2 * (base + k) + 1] * height.toDouble()
            // k: 0 = centre, 1..4 = edges a, b, c, d
            val ac = hypot(x(1) - x(3), y(1) - y(3))
            val bd = hypot(x(2) - x(4), y(2) - y(4))
            return (ac + bd) / 2
        }
        val d = (eye(0) + eye(5)) / 2
        return if (d >= MIN_IRIS_PX) d else null
    }

    /**
     * Pixel focal length of the analysis image from CameraCharacteristics: focal_mm / sensor_long_side_mm *
     * image_long_side_px. Assumes the analysis image covers the whole sensor width (4:3 output on a 4:3
     * sensor); a cropped stream would make it wrong. Not validated.
     */
    fun focalPx(focalMm: Double, sensorWidthMm: Double, sensorHeightMm: Double, imageWidth: Int, imageHeight: Int): Double? {
        val sensorLong = maxOf(sensorWidthMm, sensorHeightMm)
        val imageLong = maxOf(imageWidth, imageHeight)
        if (focalMm <= 0 || sensorLong <= 0 || imageLong <= 0) return null
        return focalMm / sensorLong * imageLong
    }

    /** focal_px * real_size_cm / measured_px */
    fun fromFocal(focalPx: Double, irisPx: Double, irisCm: Double = AVERAGE_IRIS_CM) = focalPx * irisCm / irisPx

    /** scale / iris px (child-iris calibration) */
    fun fromScale(scalePxCm: Double, irisPx: Double) = scalePxCm / irisPx

    /** calibrate_iris_scale: median iris px * known distance. */
    fun scaleFrom(knownDistanceCm: Double, irisPxSamples: List<Double>): Double {
        require(irisPxSamples.isNotEmpty()) { "no samples" }
        val s = irisPxSamples.sorted()
        val n = s.size
        val median = if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2
        return median * knownDistanceCm
    }
}
