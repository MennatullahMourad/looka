package com.looka.app.eye

import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.ln

/**
 * Computes the 12 standardised features for the blink v2 temporal model.
 *
 * Raw 7 inputs from MediaPipe (landmark pixel coords = normalised * image size):
 *   ear_left / ear_right  — EAR = (|p2-p6|+|p3-p5|)/(2|p1-p4|); subject's left first
 *   bs_left / bs_right    — eyeBlinkLeft / eyeBlinkRight blendshapes
 *   pitch / yaw           — degrees, from the 4×4 facial transformation matrix
 *   iris_px               — mean horizontal iris diameter in pixels of the analysed image
 *
 * Transform: pitch/30, yaw/30, iris_px → ln(iris_px)
 * Rel (5): ear_left, ear_right, bs_left, bs_right, iris_px(ln) each minus their causal
 *   450-frame running median. The median RESTARTS after any no-face frame (call onMissing()).
 *   NaN values advance the window without contributing to the median.
 * Standardise: (value − mean) / std from blink_v2.json; NaN → 0.
 *
 * Not reusing Distance.kt irisPx — different formula, different purpose.
 * Fixture: ml/common/fixtures/blink_v2_landmarks_fixture.json.
 * Not thread-safe; call only from the MediaPipe result thread.
 */
class V2Features(
    val mean: FloatArray,         // [12] from blink_v2.json temporal_model.feats.standardise.mean
    val std: FloatArray,          // [12]  …standardise.std
    val medianWindow: Int = 450,
) {
    // 5 running medians for: ear_left, ear_right, bs_left, bs_right, iris_px(ln)
    private val medians = Array(5) { NaNRunningMedian(medianWindow) }

    companion object {
        /** EAR landmark indices p1..p6 (subject's left eye). */
        val EAR_LEFT  = intArrayOf(362, 385, 387, 263, 373, 380)
        /** EAR landmark indices p1..p6 (subject's right eye). */
        val EAR_RIGHT = intArrayOf(33,  160, 158, 133, 153, 144)
        /** Iris pair for the right eye horizontal diameter (from, to). */
        val IRIS_RIGHT = intArrayOf(469, 471)
        /** Iris pair for the left eye horizontal diameter (from, to). */
        val IRIS_LEFT  = intArrayOf(474, 476)

        /** EAR = (|p2-p6|+|p3-p5|) / (2|p1-p4|); NaN if |p1-p4| ≤ 1e-9. */
        fun ear(lm: Array<FloatArray>, idx: IntArray): Double {
            val denom = 2.0 * hypot(
                lm[idx[0]][0].toDouble() - lm[idx[3]][0].toDouble(),
                lm[idx[0]][1].toDouble() - lm[idx[3]][1].toDouble(),
            )
            if (denom <= 1e-9) return Double.NaN
            val a = hypot(lm[idx[1]][0].toDouble() - lm[idx[5]][0].toDouble(), lm[idx[1]][1].toDouble() - lm[idx[5]][1].toDouble())
            val b = hypot(lm[idx[2]][0].toDouble() - lm[idx[4]][0].toDouble(), lm[idx[2]][1].toDouble() - lm[idx[4]][1].toDouble())
            return (a + b) / denom
        }

        /** Mean of two horizontal iris diameters: (|lm[469]-lm[471]| + |lm[474]-lm[476]|) / 2, in pixels. */
        fun irisPx(lm: Array<FloatArray>): Double {
            fun d(a: Int, b: Int) = hypot(
                lm[a][0].toDouble() - lm[b][0].toDouble(),
                lm[a][1].toDouble() - lm[b][1].toDouble(),
            )
            return (d(IRIS_RIGHT[0], IRIS_RIGHT[1]) + d(IRIS_LEFT[0], IRIS_LEFT[1])) / 2.0
        }

        /**
         * Pitch and yaw in degrees from the 4×4 facial transformation matrix (row-major, 16 floats).
         * R = Rz(roll) Ry(yaw) Rx(pitch):
         *   pitch = atan2(R[2][1], R[2][2]) = atan2(m[9],  m[10])
         *   yaw   = atan2(−R[2][0], hypot(R[2][1], R[2][2])) = atan2(−m[8], hypot(m[9], m[10]))
         * Returns null if size < 16.
         */
        fun pitchYaw(m: FloatArray): DoubleArray? {
            if (m.size < 16) return null
            val r20 = m[8].toDouble(); val r21 = m[9].toDouble(); val r22 = m[10].toDouble()
            return doubleArrayOf(
                Math.toDegrees(atan2(r21, r22)),
                Math.toDegrees(atan2(-r20, hypot(r21, r22))),
            )
        }

        /**
         * Compute raw 7 values from MediaPipe outputs.
         * lm: landmark pixel coords (x, y) — size ≥ 477.
         * matrix: 4×4 transformation matrix, row-major (16 floats).
         * Returns null if the matrix is too small or the landmark count is < 477.
         */
        fun computeRaw(lm: Array<FloatArray>, bsLeft: Float, bsRight: Float, matrix: FloatArray): DoubleArray? {
            if (lm.size < 477) return null
            val py = pitchYaw(matrix) ?: return null
            return doubleArrayOf(ear(lm, EAR_LEFT), ear(lm, EAR_RIGHT), bsLeft.toDouble(), bsRight.toDouble(),
                py[0], py[1], irisPx(lm))
        }
    }

    /** No face this frame; resets the running-median history so the next run starts fresh. */
    fun onMissing() { medians.forEach { it.reset() } }

    /**
     * Add one frame and return the 12 standardised features.
     * raw: [ear_left, ear_right, bs_left, bs_right, pitch, yaw, iris_px] — any may be NaN.
     */
    fun addFrame(raw: DoubleArray): FloatArray {
        val earL = raw[0]; val earR = raw[1]; val bsL = raw[2]; val bsR = raw[3]
        val pitch = raw[4]; val yaw = raw[5]; val iris = raw[6]

        val pitchT = pitch / 30.0
        val yawT   = yaw   / 30.0
        val lnIris = if (iris > 0.0 && iris.isFinite()) ln(iris) else Double.NaN

        val relVals = doubleArrayOf(earL, earR, bsL, bsR, lnIris)
        val rel = DoubleArray(5) { i ->
            val v = relVals[i]
            val med = medians[i].add(v)
            if (!v.isFinite() || !med.isFinite()) Double.NaN else v - med
        }

        val feat = doubleArrayOf(earL, earR, bsL, bsR, pitchT, yawT, lnIris,
            rel[0], rel[1], rel[2], rel[3], rel[4])

        return FloatArray(12) { i ->
            val v = feat[i]
            if (!v.isFinite() || std[i] == 0f) 0f
            else { val s = ((v - mean[i]) / std[i]).toFloat(); if (s.isFinite()) s else 0f }
        }
    }

    /**
     * Running median of the last [window] finite values; NaN entries advance the ring without counting.
     * Keeps a sorted array for O(window) insert/remove per frame — fast enough at 15 fps with window = 450.
     */
    internal class NaNRunningMedian(private val window: Int) {
        private val ring   = DoubleArray(window)  // values in arrival order (may include NaN)
        private val sorted = DoubleArray(window)  // sorted finite values only
        private var size   = 0   // non-NaN count in sorted
        private var oldest = 0   // ring write head
        private var total  = 0   // total entries placed in ring (NaN + finite)

        fun reset() { size = 0; oldest = 0; total = 0 }

        /** Add a value; returns the current median (NaN if no finite values seen). */
        fun add(v: Double): Double {
            if (total == window) {
                val old = ring[oldest]
                if (old.isFinite()) remove(old)
            }
            ring[oldest] = v
            oldest = (oldest + 1) % window
            if (total < window) total++
            if (v.isFinite()) insert(v)
            return median()
        }

        private fun insert(v: Double) {
            var lo = 0; var hi = size
            while (lo < hi) { val m = (lo + hi) ushr 1; if (sorted[m] < v) lo = m + 1 else hi = m }
            sorted.copyInto(sorted, lo + 1, lo, size); sorted[lo] = v; size++
        }

        private fun remove(v: Double) {
            val lo = sorted.binarySearch(v, 0, size)
            if (lo >= 0) { sorted.copyInto(sorted, lo, lo + 1, size); size-- }
        }

        internal fun median(): Double = if (size == 0) Double.NaN
            else (sorted[(size - 1) / 2] + sorted[size / 2]) / 2.0
    }
}
