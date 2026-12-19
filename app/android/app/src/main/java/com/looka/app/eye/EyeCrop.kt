package com.looka.app.eye

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.sin

/**
 * Eye patches for the blink CNN — a port of ml/scripts/eye_crop.py `crop_eyes` (RT-BENE style), so the phone
 * sees the same 60 x 36 gray patches the model was trained on (MPEblink, ml/notebooks/prepare_mpeblink_colab.ipynb).
 *   1. roll angle from the two eye-corner midpoints (33/133 = subject's right eye, 362/263 = subject's left eye);
 *   2. per eye a box: width = corner distance along the eye line × (1 + margin 1.0), height = width × 36/60,
 *      centred on the corner midpoint;
 *   3. ONE affine warp from the full frame to 60 × 36, bicubic (OpenCV warpAffine INTER_CUBIC, a = -0.75,
 *      border 0), done the OpenCV way: source coordinates in 1/32 px and a 16-tap weight table in 1/32768;
 *   4. gray like PIL convert("L"): (R·19595 + G·38470 + B·7471 + 0x8000) >> 16 (Pillow's integer form of
 *      R·299/1000 + G·587/1000 + B·114/1000).
 * Input = the SAME upright bitmap MediaPipe received (not mirrored), as packed RGB ints (0xAARRGGBB; alpha
 * ignored), and landmark pixel coords = normalised × that bitmap's width / height. Plain Kotlin, unit-tested
 * against ml/manifests/eye_crop_golden.json. Patches live in memory only: never saved or logged.
 */
object EyeCrop {
    const val PATCH_W = 60
    const val PATCH_H = 36
    private const val MARGIN_RATIO = 1.0
    val RIGHT_EYE = intArrayOf(33, 133) // outer, inner corner
    val LEFT_EYE = intArrayOf(362, 263) // inner, outer corner

    /** Gray patches 0..255, 60 × 36 row-major; `inside` = false if a box corner leaves the frame. */
    class Patches(val left: FloatArray, val right: FloatArray, val inside: Boolean)

    /**
     * `corners` = pixel coords [x33, y33, x133, y133, x362, y362, x263, y263].
     * Returns null when an eye box is narrower than 2 px (eye_crop.py returns None, None, False).
     */
    fun crop(rgb: IntArray, width: Int, height: Int, corners: DoubleArray): Patches? {
        val rx = (corners[0] + corners[2]) / 2
        val ry = (corners[1] + corners[3]) / 2
        val lx = (corners[4] + corners[6]) / 2
        val ly = (corners[5] + corners[7]) / 2
        val angle = Math.toDegrees(atan2(ly - ry, lx - rx))
        val rad = Math.toRadians(-angle)
        var inside = true
        val out = arrayOfNulls<FloatArray>(2)
        // same order as eye_crop.py: left (362, 263) then right (33, 133)
        for ((i, eye) in listOf(intArrayOf(4, 6), intArrayOf(0, 2)).withIndex()) {
            val ax = corners[eye[0]]; val ay = corners[eye[0] + 1]
            val bx = corners[eye[1]]; val by = corners[eye[1] + 1]
            val cx = (ax + bx) / 2
            val cy = (ay + by) / 2
            val w = abs(cos(rad) * (bx - ax) - sin(rad) * (by - ay)) // corner distance along the aligned eye line
            val boxW = w * (1 + MARGIN_RATIO)
            if (boxW < 2) return null
            val m = rotationMatrix(cx, cy, angle, PATCH_W / boxW)
            m[2] += PATCH_W / 2.0 - cx
            m[5] += PATCH_H / 2.0 - cy
            val inv = invertAffine(m)
            // box corners back in the source image
            for ((px, py) in listOf(0 to 0, PATCH_W to 0, 0 to PATCH_H, PATCH_W to PATCH_H)) {
                val sx = inv[0] * px + inv[1] * py + inv[2]
                val sy = inv[3] * px + inv[4] * py + inv[5]
                if (sx < 0 || sy < 0 || sx > width || sy > height) inside = false
            }
            out[i] = toGray(warpCubic(rgb, width, height, inv))
        }
        return Patches(out[0]!!, out[1]!!, inside)
    }

    /** cv2.getRotationMatrix2D: [a, b, (1-a)cx - b cy, -b, a, b cx + (1-a)cy], a = s cos θ, b = s sin θ. */
    private fun rotationMatrix(cx: Double, cy: Double, angleDeg: Double, scale: Double): DoubleArray {
        val t = Math.toRadians(angleDeg)
        val a = cos(t) * scale
        val b = sin(t) * scale
        return doubleArrayOf(a, b, (1 - a) * cx - b * cy, -b, a, b * cx + (1 - a) * cy)
    }

    /** cv2.invertAffineTransform. */
    private fun invertAffine(m: DoubleArray): DoubleArray {
        var d = m[0] * m[4] - m[1] * m[3]
        d = if (d != 0.0) 1.0 / d else 0.0
        val a11 = m[4] * d; val a22 = m[0] * d
        val a12 = -m[1] * d; val a21 = -m[3] * d
        val b1 = -a11 * m[2] - a12 * m[5]
        val b2 = -a21 * m[2] - a22 * m[5]
        return doubleArrayOf(a11, a12, b1, a21, a22, b2)
    }

    // --- OpenCV warpAffine INTER_CUBIC for 8-bit images (imgwarp.cpp) ---

    private const val INTER_BITS = 5
    private const val INTER_TAB_SIZE = 1 shl INTER_BITS // 32
    private const val AB_BITS = 10
    private const val AB_SCALE = 1 shl AB_BITS
    private const val COEF_BITS = 15
    private const val COEF_SCALE = 1 shl COEF_BITS

    /** 16 fixed-point weights per (fy, fx) sub-pixel cell, built like OpenCV's initInterTab2D. */
    private val cubicTab: Array<IntArray> by lazy {
        val c1 = Array(INTER_TAB_SIZE) { cubicCoeffs(it.toFloat() / INTER_TAB_SIZE) }
        Array(INTER_TAB_SIZE * INTER_TAB_SIZE) { idx ->
            val cy = c1[idx / INTER_TAB_SIZE]
            val cxs = c1[idx % INTER_TAB_SIZE]
            val itab = IntArray(16)
            var isum = 0
            for (k1 in 0 until 4) for (k2 in 0 until 4) {
                val v = cy[k1] * cxs[k2]
                val iv = Math.round(v * COEF_SCALE).coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                itab[k1 * 4 + k2] = iv
                isum += iv
            }
            if (isum != COEF_SCALE) {
                val diff = isum - COEF_SCALE
                var mk1 = 2; var mk2 = 2; var bigK1 = 2; var bigK2 = 2
                for (k1 in 2..3) for (k2 in 2..3) {
                    if (itab[k1 * 4 + k2] < itab[mk1 * 4 + mk2]) { mk1 = k1; mk2 = k2 }
                    else if (itab[k1 * 4 + k2] > itab[bigK1 * 4 + bigK2]) { bigK1 = k1; bigK2 = k2 }
                }
                if (diff < 0) itab[bigK1 * 4 + bigK2] -= diff else itab[mk1 * 4 + mk2] -= diff
            }
            itab
        }
    }

    /** OpenCV interpolateCubic, A = -0.75 (float maths like OpenCV). */
    private fun cubicCoeffs(x: Float): FloatArray {
        val a = -0.75f
        val c0 = ((a * (x + 1) - 5 * a) * (x + 1) + 8 * a) * (x + 1) - 4 * a
        val c1 = ((a + 2) * x - (a + 3)) * x * x + 1
        val c2 = ((a + 2) * (1 - x) - (a + 3)) * (1 - x) * (1 - x) + 1
        return floatArrayOf(c0, c1, c2, 1f - c0 - c1 - c2)
    }

    /** cvRound for the fixed-point coordinate maths. */
    private fun cvRound(v: Double): Int = Math.rint(v).toInt()

    /** Returns 3 channels (R, G, B) of the 60 × 36 patch, uint8 values, row-major, interleaved. */
    private fun warpCubic(rgb: IntArray, width: Int, height: Int, inv: DoubleArray): IntArray {
        val dst = IntArray(PATCH_W * PATCH_H * 3)
        val roundDelta = AB_SCALE / INTER_TAB_SIZE / 2
        for (y in 0 until PATCH_H) {
            val x0 = cvRound((inv[1] * y + inv[2]) * AB_SCALE) + roundDelta
            val y0 = cvRound((inv[4] * y + inv[5]) * AB_SCALE) + roundDelta
            for (x in 0 until PATCH_W) {
                val xx = (x0 + cvRound(inv[0] * x * AB_SCALE)) shr (AB_BITS - INTER_BITS)
                val yy = (y0 + cvRound(inv[3] * x * AB_SCALE)) shr (AB_BITS - INTER_BITS)
                val sx = (xx shr INTER_BITS) - 1
                val sy = (yy shr INTER_BITS) - 1
                val w = cubicTab[(yy and (INTER_TAB_SIZE - 1)) * INTER_TAB_SIZE + (xx and (INTER_TAB_SIZE - 1))]
                var r = 0; var g = 0; var b = 0
                for (k1 in 0 until 4) {
                    val py = sy + k1
                    if (py < 0 || py >= height) continue // border constant 0
                    for (k2 in 0 until 4) {
                        val px = sx + k2
                        if (px < 0 || px >= width) continue
                        val p = rgb[py * width + px]
                        val wk = w[k1 * 4 + k2]
                        r += ((p shr 16) and 0xff) * wk
                        g += ((p shr 8) and 0xff) * wk
                        b += (p and 0xff) * wk
                    }
                }
                val o = (y * PATCH_W + x) * 3
                dst[o] = fixToU8(r)
                dst[o + 1] = fixToU8(g)
                dst[o + 2] = fixToU8(b)
            }
        }
        return dst
    }

    private fun fixToU8(v: Int): Int = ((v + (1 shl (COEF_BITS - 1))) shr COEF_BITS).coerceIn(0, 255)

    /** PIL convert("L"). */
    private fun toGray(rgb3: IntArray): FloatArray {
        val out = FloatArray(PATCH_W * PATCH_H)
        for (i in out.indices) {
            val r = rgb3[i * 3]; val g = rgb3[i * 3 + 1]; val b = rgb3[i * 3 + 2]
            out[i] = ((r * 19595 + g * 38470 + b * 7471 + 0x8000) shr 16).toFloat()
        }
        return out
    }
}
